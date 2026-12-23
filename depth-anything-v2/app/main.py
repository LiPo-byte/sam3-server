import base64
import binascii
import io
import os
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .model_handler import DepthEstimator
from .sections import normalize_depth, section_depth


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = DepthEstimator(
        os.environ.get("DEPTH_MODEL_PATH", "/models/depth-anything-v2"),
        device=os.environ.get("DEPTH_DEVICE") or None,
    )
    yield


app = FastAPI(title="Depth Anything V2 Small API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("DEPTH_CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class DepthRequest(BaseModel):
    image: str = Field(..., description="Base64 image or a base64 data URL")
    input_size: int = Field(
        518, ge=518, le=1036, multiple_of=14,
        description="model input size for the shorter side; larger is finer but slower",
    )


def decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        header, separator, data = data.partition(",")
        if not separator or not header.endswith(";base64"):
            raise HTTPException(status_code=400, detail="invalid base64 data URL")
    try:
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
            return image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="image dimensions are too large") from exc
    except (binascii.Error, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail="invalid base64 image") from exc


def encode_depth_png(depth: np.ndarray) -> bytes:
    """8-bit inferno PNG at the image size. Yellow is nearer; 2nd/98th percentiles keep outliers from flattening it."""
    gray = np.rint(normalize_depth(depth) * 255).astype(np.uint8)
    colored = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    buffer = io.BytesIO()
    Image.fromarray(colored).save(buffer, format="PNG")
    return buffer.getvalue()


def encode_depth_map_png(depth: np.ndarray) -> str:
    """8-bit grayscale PNG, 0-255, 255 = nearest; same 0-1 normalization as /depth_sections."""
    gray = np.rint(normalize_depth(depth) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "device": request.app.state.model.device}


@app.post(
    "/depth",
    response_class=Response,
    responses={200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}},
)
def estimate_depth(body: DepthRequest, request: Request):
    image = decode_image(body.image)
    depth = request.app.state.model.predict(image, body.input_size)
    return Response(content=encode_depth_png(depth), media_type="image/png")


class DepthMapResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    depth: str = Field(..., description="base64 grayscale PNG, 0-255, 255 = nearest")


@app.post("/depth_map", response_model=DepthMapResponse)
def depth_map(body: DepthRequest, request: Request):
    """Return the normalized depth map as a grayscale PNG; 1 / 255 = nearest, relative within this image."""
    image = decode_image(body.image)
    start = time.time()
    depth = request.app.state.model.predict(image, body.input_size)
    elapsed_ms = int((time.time() - start) * 1000)
    return DepthMapResponse(
        width=image.width,
        height=image.height,
        elapsed_ms=elapsed_ms,
        depth=encode_depth_map_png(depth),
    )


class Section(BaseModel):
    model_config = ConfigDict(extra="allow")
    path: str = ""
    label_pos: str = ""


class Group(BaseModel):
    model_config = ConfigDict(extra="allow")
    section_list: list[Section] = Field(default_factory=list)


class PaintConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    width: int | None = None
    height: int | None = None
    group_list: list[Group] = Field(..., min_length=1)


class DepthSectionsRequest(DepthRequest):
    config: dict = Field(..., description="paint config (version, width, height, group_list, ...); paths use image pixels")


@app.post("/depth_sections")
def depth_sections(body: DepthSectionsRequest, request: Request):
    """Return the config with a `depth` (0-1, 1 = nearest, relative within this image) on every section."""
    try:
        config = PaintConfig.model_validate(body.config)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_input=False)) from exc
    image = decode_image(body.image)
    if (config.width, config.height) != (None, None) and (config.width, config.height) != image.size:
        raise HTTPException(
            status_code=400,
            detail=f"image is {image.width}x{image.height} but config is {config.width}x{config.height}")

    depth = normalize_depth(request.app.state.model.predict(image, body.input_size))
    groups = []
    for group, raw_group in zip(config.group_list, body.config["group_list"]):
        if not group.section_list:
            groups.append(raw_group)
            continue
        sections = []
        for section, raw_section in zip(group.section_list, raw_group.get("section_list") or []):
            value = section_depth(depth, section.path, section.label_pos)
            sections.append({**raw_section, "depth": None if value is None else round(value, 4)})
        groups.append({**raw_group, "section_list": sections})
    return {**body.config, "group_list": groups}
