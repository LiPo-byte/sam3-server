import base64
import binascii
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .model_handler import BiRefNetSegmenter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("birefnet")

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path = os.environ.get("BIREFNET_MODEL_PATH", "/models/BiRefNet")
    state["model"] = BiRefNetSegmenter(model_path, device=os.environ.get("BIREFNET_DEVICE") or None)
    yield
    state.clear()


app = FastAPI(title="BiRefNet Matting API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("BIREFNET_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class MattingRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, data URL prefix is allowed")


class MattingResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    foreground: str = Field(..., description="base64 PNG, subject with alpha")
    background: str = Field(..., description="base64 PNG, original pixels with the subject punched out")


class MattingPointsRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, data URL prefix is allowed")
    points: list[tuple[float, float]] = Field(
        default_factory=list, description="[[x, y], ...] in image pixel coordinates")
    threshold: float = Field(0.5, gt=0, lt=1, description="a point whose subject score reaches this is foreground")


class MattingPointsResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    types: list[Literal["foreground", "background"] | None] = Field(
        ..., description="one per point; null when the point is outside the image")
    scores: list[float | None] = Field(..., description="subject score 0-1 per point, the /matting alpha / 255")


class MattingMaskResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    mask: str = Field(..., description="base64 grayscale PNG, 0-255, higher means more likely foreground")


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def _encode_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    model = state.get("model")
    return {"status": "ok" if model else "loading", "device": model.device if model else None}


@app.post("/matting", response_model=MattingResponse)
def matting(req: MattingRequest):
    image = _decode_image(req.image)
    start = time.time()
    foreground, background = state["model"].separate(image)
    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("matting %dx%d %dms", image.width, image.height, elapsed_ms)
    return MattingResponse(
        width=image.width,
        height=image.height,
        elapsed_ms=elapsed_ms,
        foreground=_encode_png(foreground),
        background=_encode_png(background),
    )


@app.post("/matting_points", response_model=MattingPointsResponse)
def matting_points(req: MattingPointsRequest):
    image = _decode_image(req.image)
    start = time.time()
    mask = state["model"].subject_mask(image)
    scores = [round(float(mask[int(y), int(x)]), 4) if 0 <= x < image.width and 0 <= y < image.height else None
              for x, y in req.points]
    types = [None if s is None else "foreground" if s >= req.threshold else "background" for s in scores]
    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("matting_points %dx%d points=%d foreground=%d %dms",
                image.width, image.height, len(types), types.count("foreground"), elapsed_ms)
    return MattingPointsResponse(
        width=image.width, height=image.height, elapsed_ms=elapsed_ms, types=types, scores=scores)


@app.post("/matting_mask", response_model=MattingMaskResponse)
def matting_mask(req: MattingRequest):
    image = _decode_image(req.image)
    start = time.time()
    mask = state["model"].subject_mask(image)
    mask_u8 = np.clip(np.rint(mask * 255), 0, 255).astype(np.uint8)
    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("matting_mask %dx%d %dms", image.width, image.height, elapsed_ms)
    return MattingMaskResponse(
        width=image.width,
        height=image.height,
        elapsed_ms=elapsed_ms,
        mask=_encode_png(Image.fromarray(mask_u8, mode="L")),
    )
