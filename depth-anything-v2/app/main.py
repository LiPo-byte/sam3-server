import base64
import binascii
import io
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from .model_handler import DepthEstimator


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
    low, high = float(depth.min()), float(depth.max())
    if high == low:
        pixels = np.zeros(depth.shape, dtype=np.uint16)
    else:
        scaled = np.clip((depth - low) / (high - low), 0.0, 1.0)
        pixels = np.rint(scaled * 65535).astype(np.uint16)

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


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
