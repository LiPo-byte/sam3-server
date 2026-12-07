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
    corner_ratio: float = Field(0.2, gt=0, le=0.5, description="corner crop side as a fraction of the short side")


class WatermarkBox(BaseModel):
    box: list[int]
    score: float


class CornerResult(BaseModel):
    corner: str
    box: list[int]
    watermarked: bool
    label: int
    score: float


class DetectResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    watermarked: bool
    label: int
    score: float
    boxes: list[WatermarkBox]
    corners: list[CornerResult]


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def _corner_boxes(width: int, height: int, ratio: float) -> dict[str, tuple[int, int, int, int]]:
    """Square crops of the four corners; side is `ratio` of the short side.

    The models shrink their input to about 1000px, so a corner crop keeps a small
    mark large enough to see where a full-image resize would shrink it to a few pixels.
    ratio <= 0.5 keeps the corners from overlapping.
    """
    side = max(1, int(round(min(width, height) * ratio)))
    side = min(side, width, height)
    return {
        "tl": (0, 0, side, side),
        "tr": (width - side, 0, width, side),
        "bl": (0, height - side, side, height),
        "br": (width - side, height - side, width, height),
    }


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
    regions = _corner_boxes(image.width, image.height, req.corner_ratio)
    crops = [image.crop(r) for r in regions.values()]

    threshold = float(os.environ.get("JW_THRESHOLD", "0.5"))
    corners = [
        CornerResult(corner=name, box=list(region), watermarked=bool(label) and score > threshold,
                     label=label, score=score)
        for (name, region), (label, score) in zip(regions.items(), model.classify_batch(crops))
    ]
    hits = [c for c in corners if c.watermarked]
    chosen = max(hits or corners, key=lambda c: c.score)

    boxes = []
    if req.boxes:
        found = model.detect_boxes_batch(
            crops,
            conf=float(os.environ.get("JW_YOLO_CONF", "0.25")),
            imgsz=int(os.environ.get("JW_YOLO_IMGSZ", "1024")),
            augment=os.environ.get("JW_YOLO_AUGMENT", "1") == "1",
        )
        boxes = [
            WatermarkBox(box=[box[0] + x, box[1] + y, box[2] + x, box[3] + y], score=s)
            for (x, y, _, _), per_crop in zip(regions.values(), found)
            for box, s in per_crop
        ]
    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("detect %dx%d ratio=%.2f watermarked=%s via %s score=%.4f corners=%s boxes=%d %dms",
                image.width, image.height, req.corner_ratio, bool(hits), chosen.corner, chosen.score,
                ",".join(f"{c.corner}:{int(c.watermarked)}" for c in corners), len(boxes), elapsed_ms)
    return DetectResponse(
        width=image.width,
        height=image.height,
        elapsed_ms=elapsed_ms,
        watermarked=bool(hits),
        label=1 if hits else 0,
        score=chosen.score,
        boxes=boxes,
        corners=corners,
    )
