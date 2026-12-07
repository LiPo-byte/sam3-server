import base64
import binascii
import io
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .model_handler import JoyCaptionWatermark

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("joycaption-wm")

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["model"] = JoyCaptionWatermark(
        os.environ.get("JW_MODEL_DIR", "/models"),
        yolo_path=os.environ.get("JW_YOLO_PATH", "/models/yolo11x-train28-best.pt") or None,
        device=os.environ.get("JW_DEVICE") or None,
    )
    yield
    state.clear()


app = FastAPI(title="JoyCaption Watermark API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("JW_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class DetectRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, data URL prefix is allowed")
    boxes: bool = Field(True, description="also run YOLO to locate watermarks")


class WatermarkBox(BaseModel):
    box: list[int]
    score: float


class DetectResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    watermarked: bool
    label: int
    score: float
    boxes: list[WatermarkBox]


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


@app.get("/health")
def health():
    model = state.get("model")
    return {
        "status": "ok" if model else "loading",
        "device": model.device if model else None,
        "yolo": bool(model and model.yolo),
    }


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    image = _decode_image(req.image)
    model = state["model"]
    start = time.time()
    label, score = model.classify(image)
    boxes = []
    if req.boxes:
        boxes = [WatermarkBox(box=box, score=s) for box, s in model.detect_boxes(
            image,
            conf=float(os.environ.get("JW_YOLO_CONF", "0.25")),
            imgsz=int(os.environ.get("JW_YOLO_IMGSZ", "1024")),
            augment=os.environ.get("JW_YOLO_AUGMENT", "1") == "1",
        )]
    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("detect %dx%d label=%d score=%.4f boxes=%d %dms",
                image.width, image.height, label, score, len(boxes), elapsed_ms)
    return DetectResponse(
        width=image.width,
        height=image.height,
        elapsed_ms=elapsed_ms,
        watermarked=bool(label),
        label=label,
        score=score,
        boxes=boxes,
    )
