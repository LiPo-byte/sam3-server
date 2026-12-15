import base64
import binascii
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .recolor import Sampler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("pipeline")

DEPTH_URL = os.environ.get("DEPTH_URL", "http://depth-anything-v2-api:8000").rstrip("/")
# Must stay below the gpu-worker forward timeout (50s by default).
DEPTH_TIMEOUT = float(os.environ.get("DEPTH_TIMEOUT", "40"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    with httpx.Client(timeout=DEPTH_TIMEOUT) as client:
        app.state.client = client
        yield


app = FastAPI(title="Pipeline API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("PIPELINE_CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Section(BaseModel):
    """Any extra field (id, ...) is passed through unchanged."""
    model_config = ConfigDict(extra="allow")
    path: str = ""
    label_pos: str = ""


class Group(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: int | str | None = None
    delegate_color: str | None = None
    section_list: list[Section] = Field(default_factory=list)


class PaintConfig(BaseModel):
    """Top-level fields other than group_list (version, small_regions, ...) are passed through unchanged."""
    model_config = ConfigDict(extra="allow")
    width: int | None = None
    height: int | None = None
    group_list: list[Group] = Field(..., min_length=1)


class MainRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, data URL prefix is allowed; paths use its pixel coordinates")
    config: dict = Field(..., description="paint config (version, width, height, group_list, ...), see PaintConfig")
    sampling: Literal["trimmed", "kmeans", "dominant"] = Field(
        "trimmed",
        description="trimmed: Lab median after dropping shadows/highlights; kmeans: largest of 3 Lab clusters; "
                    "dominant: sam3 /segment_order RGB mode")
    inset: int = Field(2, ge=0, le=20, description="shrink each path by this many pixels before sampling")
    trim_dark: float = Field(0.1, ge=0, lt=0.5, description="trimmed only: share of darkest pixels to drop")
    trim_bright: float = Field(0.2, ge=0, lt=0.5, description="trimmed only: share of brightest pixels to drop")
    depth_input_size: int = Field(518, description="passed to depth-anything-v2 as input_size (518-1036, multiple of 14)")


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def fetch_depth_sections(client: httpx.Client, image: str, config: dict, input_size: int) -> dict:
    """Call depth-anything-v2 /depth_sections; returns the config with `depth` on every section."""
    try:
        resp = client.post(f"{DEPTH_URL}/depth_sections",
                           json={"image": image, "config": config, "input_size": input_size})
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="depth_sections timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"depth_sections unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"depth_sections {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


@app.get("/health")
def health():
    return {"status": "ok", "depth_url": DEPTH_URL}


@app.post("/main")
def main(req: MainRequest, request: Request):
    """Re-sample every section's color and return the config with one group per section."""
    try:
        config = PaintConfig.model_validate(req.config)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors(include_url=False, include_input=False))
    image = _decode_image(req.image)
    if (config.width, config.height) != (None, None) and (config.width, config.height) != image.size:
        raise HTTPException(
            status_code=400,
            detail=f"image is {image.width}x{image.height} but config is {config.width}x{config.height}")

    start = time.time()
    depth_config = fetch_depth_sections(request.app.state.client, req.image, req.config, req.depth_input_size)
    depth_ms = int((time.time() - start) * 1000)
    try:
        config = PaintConfig.model_validate(depth_config)
    except ValidationError as e:
        raise HTTPException(status_code=502, detail=f"depth_sections returned an invalid config: {e}") from e

    sampler = Sampler(np.asarray(image), req.sampling, req.inset, req.trim_dark, req.trim_bright)
    sampled = 0
    raw_groups = depth_config["group_list"]
    # Output always starts with exactly one empty head group: reuse the input's if it has one.
    head_given = not config.group_list[0].section_list
    groups = [raw_groups[0] if head_given else {
        "id": sampled,
        "delegate_color": '',
        "section_list": [],
    }]
    for index, (group, raw_group) in enumerate(zip(config.group_list, raw_groups)):
        if index == 0 and head_given:
            continue
        # Other groups without sections are kept unchanged in place.
        if not group.section_list:
            groups.append(raw_group)
            continue
        for section, raw_section in zip(group.section_list, raw_group.get("section_list") or []):
            sampled += 1
            groups.append({
                "id": sampled,
                "delegate_color": sampler.sample(section.path, section.label_pos),
                "section_list": [raw_section],
            })

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("main %dx%d sampling=%s sections=%d empty=%d depth=%dms total=%dms",
                image.width, image.height, req.sampling, sampled,
                sum(bool(g.get("section_list")) and not g.get("delegate_color") for g in groups),
                depth_ms, elapsed_ms)
    return {**depth_config, "group_list": groups}
