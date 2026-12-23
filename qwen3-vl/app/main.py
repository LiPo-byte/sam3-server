import base64
import binascii
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .model_handler import Qwen3VLCaptioner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("qwen3-vl")

state: dict = {}

DEFAULT_PROMPT = """你是一个图像分析助手。请分析这张涂色图，用于后续的图像分割。

要求：
1. 物体名必须是英文、单数、小写的短名词，1 到 2 个单词，例如 dog、tree、cloud、hot air balloon。
2. 只列独立的物体或区域（如人物、动物、植物、建筑、天空、地面、水面）。不要列部位（如 eye、tail、hand）、颜色、风格、材质或形容词。
3. 同一类物体只写一次，不要编号（写 tree，不写 tree1、tree2）。
4. 不要漏掉大面积的背景区域，例如 sky、ground、grass、water、wall、floor。
5. subject 是画面的主体，也就是最吸引注意力的物体，通常 1 到 2 个，必须同时出现在 objects 里。
6. type 只能从这几个值里选一个：animal、person、landscape、object、abstract。
   - animal：主体是动物
   - person：主体是人物
   - landscape：风景，没有明显的单一主体
   - object：主体是物品，如食物、交通工具、建筑
   - abstract：抽象图案或曼陀罗，没有可命名的具体物体
   - text：文字，主体是文字或者艺术字体。
7. 如果 type 是 abstract，subject 和 objects 可以为空数组。
8. 只输出 JSON，不要输出任何解释或 Markdown 代码块标记。
9. 不管 type 是什么，动物和人物都要加类别前缀，subject 和 objects 里写法一致：
   - 动物写成 animal-动物名，例如 animal-dog、animal-cat、animal-bird。
   - 人物写成 person-称呼，例如 person-woman、person-man、person-girl、person-boy、person-baby；看不出是谁时写 person-person。
   - 其他物体不加前缀，例如 tree、sky、house。

输出格式：
{"type": "animal", "subject": ["animal-dog"], "objects": ["animal-dog", "person-girl", "grass", "tree", "cloud", "sky"]}
"""

MAX_SIDE = 1280
ALLOWED_TYPES = {"animal", "person", "landscape", "object", "abstract", "text"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path = os.environ.get("QWEN_VL_MODEL_PATH", "/models/Qwen3-VL-4B-Instruct")
    state["model"] = Qwen3VLCaptioner(model_path, device=os.environ.get("QWEN_VL_DEVICE") or None)
    yield
    state.clear()


app = FastAPI(title="Qwen3-VL Object List API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("QWEN_VL_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ObjectsRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, data URL prefix is allowed")
    prompt: str | None = Field(None, description="override the default object-list prompt")
    max_new_tokens: int = Field(512, ge=32, le=2048)


class ObjectsResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    type: str | None
    subject: list[str]
    objects: list[str]
    raw: str


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def _shrink(image: Image.Image) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if longest <= MAX_SIDE:
        return image
    scale = MAX_SIDE / longest
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)


def _parse_objects(text: str) -> tuple[str | None, list[str], list[str]]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise HTTPException(status_code=502, detail="model did not return JSON")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=502, detail=f"model JSON parse failed: {e}") from e
    kind = data.get("type")
    if kind not in ALLOWED_TYPES:
        kind = None
    subject = [str(x).strip() for x in (data.get("subject") or []) if str(x).strip()]
    objects = [str(x).strip() for x in (data.get("objects") or []) if str(x).strip()]
    return kind, subject, objects


@app.get("/health")
def health():
    model = state.get("model")
    return {"status": "ok" if model else "loading", "device": model.device if model else None}


@app.post("/objects", response_model=ObjectsResponse)
def list_objects(req: ObjectsRequest):
    image = _decode_image(req.image)
    start = time.time()
    raw = state["model"].generate(_shrink(image), req.prompt or DEFAULT_PROMPT, req.max_new_tokens)
    kind, subject, objects = _parse_objects(raw)
    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("objects %dx%d %dms type=%s n=%d", image.width, image.height, elapsed_ms, kind, len(objects))
    return ObjectsResponse(
        width=image.width,
        height=image.height,
        elapsed_ms=elapsed_ms,
        type=kind,
        subject=subject,
        objects=objects,
        raw=raw,
    )
