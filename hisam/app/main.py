import base64
import binascii
import hashlib
import io
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .model_handler import HiSamSegmenter
from .svg_path import mask_to_svg_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("hisam")

state: dict = {}

CACHE_SIZE = int(os.environ.get("HISAM_CACHE_SIZE", "8"))
_mask_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_cache_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["model"] = HiSamSegmenter(
        os.environ.get("HISAM_MODEL_PATH", "/models/hisam"),
        os.environ.get("HISAM_CHECKPOINT", "sam_tss_l_textseg.pth"),
        model_type=os.environ.get("HISAM_MODEL_TYPE", "vit_l"),
        device=os.environ.get("HISAM_DEVICE") or None,
    )
    yield
    state.clear()


app = FastAPI(title="Hi-SAM Text Stroke API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("HISAM_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class StrokeHitRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, data URL prefix is allowed")
    points: list[tuple[float, float]] = Field(
        default_factory=list, description="[[x, y], ...] in image pixel coordinates")
    tolerance: float = Field(2, ge=0, description="a point within this many pixels of a stroke counts as a hit")
    patch_mode: bool = Field(False, description="sliding window inference, slower but better on small text")
    mask_threshold: float = Field(0.5, gt=0, lt=1)
    return_path: bool = Field(True, description="also return the stroke mask as an SVG path")
    simplify: float = Field(1.0, ge=0, description="approxPolyDP epsilon in pixels, 0 disables simplification")
    min_area: float = Field(4, ge=0, description="drop contours smaller than this area in pixels")


class StrokeHitResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    cached: bool = Field(..., description="the stroke mask was reused from an earlier request with the same image")
    hits: list[bool]
    path: str = ""


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def _cache_get(key: str) -> np.ndarray | None:
    with _cache_lock:
        mask = _mask_cache.get(key)
        if mask is not None:
            _mask_cache.move_to_end(key)
        return mask


def _cache_put(key: str, mask: np.ndarray) -> None:
    if CACHE_SIZE <= 0:
        return
    with _cache_lock:
        _mask_cache[key] = mask
        _mask_cache.move_to_end(key)
        while len(_mask_cache) > CACHE_SIZE:
            _mask_cache.popitem(last=False)


def point_hit(mask: np.ndarray, x: float, y: float, tolerance: float) -> bool:
    h, w = mask.shape
    ix, iy = int(x), int(y)
    if tolerance <= 0:
        return 0 <= ix < w and 0 <= iy < h and mask[iy, ix] > 0
    r = int(math.ceil(tolerance))
    x0, x1 = max(ix - r, 0), min(ix + r + 1, w)
    y0, y1 = max(iy - r, 0), min(iy + r + 1, h)
    if x0 >= x1 or y0 >= y1:
        return False
    yy, xx = np.ogrid[y0:y1, x0:x1]
    near = (xx - ix) ** 2 + (yy - iy) ** 2 <= tolerance ** 2
    return bool((mask[y0:y1, x0:x1] > 0)[near].any())


@app.get("/health")
def health():
    model = state.get("model")
    return {"status": "ok" if model else "loading", "device": model.device if model else None}


@app.post("/stroke_hit", response_model=StrokeHitResponse)
def stroke_hit(req: StrokeHitRequest):
    key = hashlib.sha1(
        f"{req.patch_mode}|{req.mask_threshold}|{req.image.split(',', 1)[-1]}".encode()).hexdigest()
    image = _decode_image(req.image)
    start = time.time()

    mask = _cache_get(key)
    cached = mask is not None
    if mask is None or mask.shape != (image.height, image.width):
        mask = state["model"].segment(image, req.patch_mode, req.mask_threshold)
        _cache_put(key, mask)
        cached = False

    hits = [point_hit(mask, x, y, req.tolerance) for x, y in req.points]
    path = mask_to_svg_path(mask, simplify=req.simplify, min_area=req.min_area) if req.return_path else ""

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("stroke_hit %dx%d points=%d hits=%d cached=%s patch=%s %dms",
                image.width, image.height, len(hits), sum(hits), cached, req.patch_mode, elapsed_ms)
    return StrokeHitResponse(
        width=image.width, height=image.height, elapsed_ms=elapsed_ms, cached=cached, hits=hits, path=path)
