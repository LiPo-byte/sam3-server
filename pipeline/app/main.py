import base64
import binascii
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from app.svg_raster import rasterize_path
from app.color import _rgb_to_lab, _delta_e2000

from .recolor import Sampler
from .small_regions import ADJACENT_GAP_RATIO, _split_spatial, apply_small_region_rules, normalize_path, small_paths
from .svg_path import mask_to_svg_path
from .svg_raster import rasterize_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("pipeline")

DEPTH_URL = os.environ.get("DEPTH_URL", "http://depth-anything-v2-api:8000").rstrip("/")
QWEN3VL_URL = os.environ.get("QWEN3VL_URL", "http://qwen3-vl-api:8000").rstrip("/")
HISAM_URL = os.environ.get("HISAM_URL", "http://hisam-api:8000").rstrip("/")
BIREFNET_URL = os.environ.get("BIREFNET_URL", "http://birefnet-api:8000").rstrip("/")
SAM3_URL = os.environ.get("SAM3_URL", "http://sam3-api:8000").rstrip("/")
# DEPTH_URL = os.environ.get("DEPTH_URL", "http://192.168.1.106:32104").rstrip("/")
# QWEN3VL_URL = os.environ.get("QWEN3VL_URL", "http://192.168.1.106:32106").rstrip("/")
# HISAM_URL = os.environ.get("HISAM_URL", "http://192.168.1.106:32103").rstrip("/")
# BIREFNET_URL = os.environ.get("BIREFNET_URL", "http://192.168.1.106:32101").rstrip("/")
# SAM3_URL = os.environ.get("SAM3_URL", "http://192.168.1.106:32100").rstrip("/")
# Must stay below the gpu-worker forward timeout (50s by default).
DEPTH_TIMEOUT = float(os.environ.get("DEPTH_TIMEOUT", "40"))
QWEN3VL_TIMEOUT = float(os.environ.get("QWEN3VL_TIMEOUT", "40"))
HISAM_TIMEOUT = float(os.environ.get("HISAM_TIMEOUT", "40"))
BIREFNET_TIMEOUT = float(os.environ.get("BIREFNET_TIMEOUT", "40"))
SAM3_TIMEOUT = float(os.environ.get("SAM3_TIMEOUT", "40"))
# Tag for label points that fall outside every sam3 mask.
DEFAULT_TAG = "other"
# data_map key for sections hisam marks as text.
TEXT_KEY = "text"
# Category prefixes qwen3-vl puts on object names (animal-dog, person-woman); sam3 prompts must not carry them.
CATEGORY_PREFIXES = ("animal-", "person-")
# sam3 does not find text; hisam stroke components become text instances instead.
TEXT_PROMPT = "text"
TEXT_MIN_AREA = 4
# hisam marks only the front face of 3D letters; sam3 finds whole letters, sides included, with this prompt.
WORD_PROMPT = "word"
# A sam3 word mask counts as text only when at least this share of it is hisam strokes.
WORD_STROKE_RATIO = 0.3
# Same-color text stays one group only while neighbouring sections' vertical gap is within this many px.
TEXT_Y_GAP = 16
# Sections that miss every instance become their own other_* instances.
OTHER_PROMPT = "other"
SECTION_HIT_RATIO = 0.5
# Worn decor joins an animal when its mask comes within this share of the image diagonal of the animal's mask.
DECOR_TOUCH_RATIO = 0.01
ANIMAL_DECOR_PROMPT = """你是一个图像分析助手。请找出这张图里动物身上穿戴的装饰，用于后续的图像分割。

要求：
1. 只列穿在、戴在、系在或套在动物身上的东西，任何装饰都算，例如帽子、头饰、蝴蝶结、项圈、项链、眼镜、衣服、围巾、花环。
2. 不要列动物自身的部位（如 ear、horn、antler、tail、fur），不要列动物旁边、手里或嘴里的物体，也不要列人物身上的东西。
3. 名称必须是英文、单数、小写的短名词，1 到 2 个单词，例如 hat、bow、collar。
4. 同一类只写一次，不要编号。
5. 没有装饰就输出空数组。
6. 只输出 JSON，不要输出任何解释或 Markdown 代码块标记。

输出格式：
{"objects": ["hat", "bow"]}
"""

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
    qwenvl_max_new_tokens: int = Field(512, ge=32, le=2048, description="passed to qwen3-vl /objects as max_new_tokens")
    color_merge_delta_e: float = Field(5, ge=0, description="data_map: sections within this CIEDE2000 share a color group")
    dark_l_max: float = Field(20, ge=0, le=100, description="colors with Lab L below this count as dark")
    dark_delta_e: float = Field(15, ge=0, description="color merge threshold between two dark colors")
    other_merge_distance: int = Field(
        30, ge=0, le=500, description="other_* sections join the same-tier instance within this many pixels")
    other_merge_max_area: float = Field(
        0.05, ge=0, le=1, description="only other_* sections smaller than this share of the image area are joined")
    matting_overlap: float = Field(
        0.5, ge=0, le=1, description="instance is foreground when this share of its pixels fall in the birefnet mask")
    other_depth_delta: float = Field(
        0.05, ge=0, le=1, description="maestro: each depth cluster of other_* sections spans at most this depth")
    merge_same_prompt: bool = Field(
        True, description="maestro: merge SAM3 instances of one prompt into one entry; false keeps each instance apart")
    prompt_depth_delta: float = Field(
        0.1, ge=0, le=1, description="maestro: with merge_same_prompt, background instances of one prompt merge only "
                                     "within depth clusters spanning at most this depth")
    background_delta_e: float = Field(
        8, ge=0, description="maestro: color merge threshold (CIEDE2000) for background entries")
    background_band_delta: float = Field(
        0.1, ge=0, le=1, description="maestro: background entries within this depth of a band's nearest entry "
                                     "share colors across entries")
    maestro_dark_delta_e: float = Field(
        7, ge=0, description="maestro: color merge threshold between two dark colors (dark_delta_e is /main's)")
    text_attach_distance: int = Field(
        20, ge=0, le=200, description="maestro: unmatched sections with more than half their area within this many "
                                      "px of the text strokes (outlines, shadows) join the text; 0 disables")
    text_bbox_attach: bool = Field(
        True, description="maestro: an other section whose whole path lies inside one text bbox joins that text "
                          "and is sorted with the text")
    text_word_attach: bool = Field(
        True, description="maestro: other sections with more than half their area inside a sam3 'word' mask that "
                          "covers text strokes (the sides of 3D letters) join the nearest text; false disables")
    small_region_rules: bool = Field(
        True, description="maestro: apply cvat submit rules to the sections listed in config detect_smaller_regions: "
                          "no group of only small sections; with >= 12 groups, each of the first/last 10 groups has "
                          "at most 10 sections, groups with small sections stay out of the first/last 5 and at most "
                          "2 in a row; no effect when the config has no detect_smaller_regions")
    max_sections_per_group: int = Field(
        30, ge=0, description="maestro: no color group has more sections than this: similar colors stop merging once "
                              "it is reached, only identical colors are split by position; 0 disables")
    person_merge_in_order: bool = Field(
        False, description="maestro: after semantic ordering, merge each person's similar colors into the earliest "
                           "matching group (color_merge_delta_e, maestro_dark_delta_e); false keeps sam3's groups")
    animal_semantic_order: bool = Field(
        True, description="maestro: foreground animal entries take inner groups and order from their own sam3 "
                          "/segment_semantic_order call (subject=animal); false keeps color merge then area order")
    animal_decor: bool = Field(
        True, description="maestro: when qwen lists an animal, ask it again for what the animals wear (hat, bow...); "
                          "worn decor touching an animal joins it and forms its own groups in the animal's order")
    semantic_section_color: bool = Field(
        True, description="maestro: sam3 /segment_semantic_order merges by the section colors sampled here, so groups "
                          "match the output colors; false lets sam3 sample its own")
    foreground_subject_priority: bool = Field(
        True, description="maestro: foreground person-* entries rank first, then foreground animal-* entries, "
                          "each near to far, regardless of qwen type; false keeps the old type-matched priority")
    subject_tag_ratio: float = Field(
        0.5, ge=0, le=1, description="maestro: person-*/animal-* are decided per tag (flower_1, other_3...): a tag "
                                     "with more than this share of its total section area inside a subject mask "
                                     "joins that subject as a whole")
    debug: bool = Field(
        False, description="maestro: true adds tag/area/delegate_color to sections and qwenvl_config, instances, "
                           "entries, birefnet_mask, depth_map to the response; false returns only the config")



def section_area(path: str, width: int, height: int) -> int:
    raster = rasterize_path(path, width, height)
    if raster is None:
        return 0
    _, _, mask = raster
    return int(mask.sum())


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]

def _merge_color(section_list: list[dict], threshold: float = 10, dark_l: float = 20,
                 dark_threshold: float = 15) -> list[dict]:
    """Group sections whose delegate_color is within `threshold` CIEDE2000 of a group's representative.

    Largest sections go first, so each group's representative color is its largest section's color;
    a section joins the closest group under its threshold, else starts a new one.
    When both colors have Lab L below `dark_l`, max(threshold, dark_threshold) applies instead: the eye
    barely tells very dark colors apart while CIEDE2000 still scores them as distinct.
    Sections without a color share one group with delegate_color "".
    """
    colored = sorted((s for s in section_list if s.get("delegate_color")), key=lambda s: -(s.get("area") or 0))
    groups = []
    if colored:
        lab = _rgb_to_lab([hex_to_rgb(s["delegate_color"]) for s in colored])   # (N, 3)
        reps = []
        for section, color in zip(colored, lab):
            if reps:
                rep_lab = np.stack(reps)
                dist = _delta_e2000(color[None, :], rep_lab)
                both_dark = (color[0] < dark_l) & (rep_lab[:, 0] < dark_l)
                within = dist < np.where(both_dark, max(threshold, dark_threshold), threshold)
                if within.any():
                    groups[int(np.where(within, dist, np.inf).argmin())]["section_list"].append(section)
                    continue
            reps.append(color)
            groups.append({"delegate_color": section["delegate_color"], "section_list": [section]})
    uncolored = [s for s in section_list if not s.get("delegate_color")]
    if uncolored:
        groups.append({"delegate_color": "", "section_list": uncolored})
    return groups


def _split_text_ygap(color_groups: list[dict], boxes: dict[int, np.ndarray],
                     max_gap: int = TEXT_Y_GAP) -> list[dict]:
    """Split a text color group when sections are separated by more than `max_gap` px vertically.

    Horizontal distance is ignored, so one line stays together. Sections whose y-ranges overlap or
    sit within `max_gap` chain into the same group.
    """
    split = []
    for group in color_groups:
        sections = group["section_list"]
        n = len(sections)
        if n <= 1:
            split.append(group)
            continue
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        ys = [(float(boxes[id(s)][1]), float(boxes[id(s)][3])) for s in sections]
        for i in range(n):
            for j in range(i + 1, n):
                gap = max(0.0, max(ys[i][0], ys[j][0]) - min(ys[i][1], ys[j][1]))
                if gap <= max_gap:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
        clusters: dict[int, list] = {}
        for i, section in enumerate(sections):
            clusters.setdefault(find(i), []).append(section)
        for members in clusters.values():
            split.append({"delegate_color": group["delegate_color"], "section_list": members})
    return split


def _cap_color_groups(color_groups: list[dict], max_sections: int, threshold: float, dark_l: float,
                      dark_threshold: float, boxes: dict[int, np.ndarray]) -> list[dict]:
    """Regroup only the color groups with more than `max_sections` sections, in place in the order.

    Such a group falls back to its identical colors (split by position when still too large), which merge again
    by similarity, largest section first, as long as the result fits. 0 disables."""
    if max_sections <= 0:
        return color_groups
    capped = []
    for group in color_groups:
        if len(group["section_list"]) <= max_sections:
            capped.append(group)
            continue
        by_color: dict[str, list[dict]] = {}
        for section in group["section_list"]:
            by_color.setdefault(section.get("delegate_color") or "", []).append(section)
        units = [{"delegate_color": color, "section_list": chunk} for color, members in by_color.items()
                 for chunk in _split_spatial(members, max_sections, boxes)]
        units.sort(key=lambda g: -max(s.get("area") or 0 for s in g["section_list"]))
        capped.extend(_merge_in_order(units, threshold, dark_l, dark_threshold, max_sections))
    return capped


def _attach_to_neighbors(instances: dict[str, tuple[int, list[dict]]], others: list[tuple[int, dict]],
                         width: int, height: int, distance: int, max_area: float) -> list[tuple[int, dict]]:
    """Append each other section to the same-tier instance with the most pixels within `distance` px of it.

    instances: {key: (tier, section_list)}, section_list is extended in place; others: [(tier, section)].
    Sections larger than max_area pixels, unrasterizable, or with no neighbor are returned as leftovers.
    Instance pixels are taken before any section is attached, so fragments don't chain through each other.
    """
    keys = list(instances)
    label = np.zeros((height, width), np.int32)
    for i, key in enumerate(keys, 1):
        for section in instances[key][1]:
            raster = rasterize_path(section.get("path") or "", width, height)
            if raster is not None:
                x0, y0, mask = raster
                label[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]][mask.astype(bool)] = i
    tier_of = np.array([-1] + [instances[key][0] for key in keys])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * distance + 1, 2 * distance + 1))

    leftover = []
    for tier, section in others:
        raster = rasterize_path(section.get("path") or "", width, height) \
            if keys and (section.get("area") or 0) <= max_area else None
        if raster is None:
            leftover.append((tier, section))
            continue
        x0, y0, mask = raster
        bx0, by0 = max(0, x0 - distance), max(0, y0 - distance)
        bx1, by1 = min(width, x0 + mask.shape[1] + distance), min(height, y0 + mask.shape[0] + distance)
        local = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        local[y0 - by0:y0 - by0 + mask.shape[0], x0 - bx0:x0 - bx0 + mask.shape[1]] = mask
        near = cv2.dilate(local, kernel).astype(bool)
        counts = np.bincount(label[by0:by1, bx0:bx1][near], minlength=len(keys) + 1)
        counts[tier_of != tier] = 0
        if counts.any():
            instances[keys[int(counts.argmax()) - 1]][1].append(section)
        else:
            leftover.append((tier, section))
    return leftover

def _summarize_sections(section_list: list[dict]) -> tuple[str | None, float | None]:
    """Area-weighted (matting_type majority, depth median) over sections; None values are skipped."""
    weighted = [(s, max(s.get("area") or 0, 1)) for s in section_list]
    foreground = sum(w for s, w in weighted if s.get("matting_type") == "foreground")
    background = sum(w for s, w in weighted if s.get("matting_type") == "background")
    matting_type = None if not foreground + background else ("foreground" if foreground >= background else "background")

    depths = sorted((s["depth"], w) for s, w in weighted if s.get("depth") is not None)
    depth = None
    half, acc = sum(w for _, w in depths) / 2, 0
    for d, w in depths:
        acc += w
        if acc >= half:
            depth = d
            break
    return matting_type, depth


def _group_key(section: dict) -> str:
    """Text sections group alone; others by top-score tag; untagged ones split by matting_type (None = background)."""
    if section["is_text"]:
        return TEXT_KEY
    tags = section["tag"]
    if tags and tags[0]["tag"] != DEFAULT_TAG:
        return tags[0]["tag"]
    return f"{DEFAULT_TAG}_foreground" if section["matting_type"] == "foreground" else f"{DEFAULT_TAG}_background"


def _entry_rank(key: str, matting_type: str | None, depth: float | None) -> tuple[int, float]:
    """Output order: foreground near to far, then text, then background (and unknown) near to far.

    depth is 0-1 with 1 = nearest; entries without depth go last within their tier.
    """
    if key == TEXT_KEY:
        return 1, 0.0
    if matting_type == "foreground":
        return 0, _near_first(depth)
    return 2, _near_first(depth)


def _near_first(depth: float | None) -> float:
    """Sort key: nearer (larger depth) first, missing depth last."""
    return -depth if depth is not None else float("inf")

def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def _decode_mask(data: str, width: int, height: int) -> np.ndarray:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        mask = Image.open(io.BytesIO(base64.b64decode(data))).convert("L")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"birefnet matting_mask returned an invalid mask: {e}") from e
    if mask.size != (width, height):
        raise HTTPException(
            status_code=502,
            detail=f"birefnet mask is {mask.width}x{mask.height} but image is {width}x{height}")
    return np.asarray(mask)


def _decode_depth(data: str, width: int, height: int) -> np.ndarray:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        depth = Image.open(io.BytesIO(base64.b64decode(data))).convert("L")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"depth_map returned an invalid depth image: {e}") from e
    if depth.size != (width, height):
        raise HTTPException(
            status_code=502,
            detail=f"depth map is {depth.width}x{depth.height} but image is {width}x{height}")
    return np.asarray(depth, dtype=np.float32) / 255.0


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


def fetch_depth_map(client: httpx.Client, image: str, input_size: int) -> dict:
    """Call depth-anything-v2 /depth_map; returns {width, height, elapsed_ms, depth} with a grayscale PNG."""
    try:
        resp = client.post(f"{DEPTH_URL}/depth_map",
                           json={"image": image, "input_size": input_size}, timeout=DEPTH_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="depth_map timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"depth_map unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"depth_map {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def fetch_qwenvl_sections(client: httpx.Client, image: str, max_new_tokens: int) -> dict:
    """Call qwen3-vl /objects with its default prompt; returns {width, height, elapsed_ms, type, subject, objects, raw}."""
    try:
        resp = client.post(f"{QWEN3VL_URL}/objects",
                           json={"image": image, "max_new_tokens": max_new_tokens},
                           timeout=QWEN3VL_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="qwenvl sections timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"qwenvl sections unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"qwenvl sections {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def fetch_animal_decor(client: httpx.Client, image: str, max_new_tokens: int) -> list[str]:
    """Ask qwen3-vl /objects what the animals wear; returns bare names. Decor only refines the result, so a
    failed call logs a warning and returns [] instead of failing the request."""
    try:
        resp = client.post(f"{QWEN3VL_URL}/objects",
                           json={"image": image, "prompt": ANIMAL_DECOR_PROMPT, "max_new_tokens": max_new_tokens},
                           timeout=QWEN3VL_TIMEOUT)
        resp.raise_for_status()
        names = resp.json().get("objects") or []
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("animal decor skipped: %s", e)
        return []
    return list(dict.fromkeys(_strip_category(name.lower()) for name in names))


def _label_point(label_pos: str) -> tuple[float, float] | None:
    try:
        x, y = (float(v) for v in str(label_pos or "").split()[:2])
    except ValueError:
        return None
    return x, y


def fetch_hisam_sections(client: httpx.Client, image: str, points: list[tuple[float, float]]) -> dict:
    """Call hisam /stroke_hit with default params; returns {width, height, elapsed_ms, cached, hits, path}."""
    try:
        resp = client.post(f"{HISAM_URL}/stroke_hit", json={"image": image, "points": points}, timeout=HISAM_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="hisam stroke_hit timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"hisam stroke_hit unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"hisam stroke_hit {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def fetch_birefnet_sections(client: httpx.Client, image: str, points: list[tuple[float, float]]) -> dict:
    """Call birefnet /matting_points with default params; returns {width, height, elapsed_ms, types, scores}."""
    try:
        resp = client.post(f"{BIREFNET_URL}/matting_points", json={"image": image, "points": points},
                           timeout=BIREFNET_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="birefnet matting_points timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"birefnet matting_points unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"birefnet matting_points {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def fetch_birefnet_mask(client: httpx.Client, image: str) -> dict:
    """Call birefnet /matting_mask; returns {width, height, elapsed_ms, mask} with mask as a grayscale PNG."""
    try:
        resp = client.post(f"{BIREFNET_URL}/matting_mask", json={"image": image}, timeout=BIREFNET_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="birefnet matting_mask timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"birefnet matting_mask unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"birefnet matting_mask {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def _strip_category(name: str) -> str:
    for prefix in CATEGORY_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):]
    return name


def fetch_sam3_sections(client: httpx.Client, image: str, prompts: list[str]) -> dict:
    """Call sam3 /segment with default params; returns {width, height, elapsed_ms, results: [{prompt, score, box, path}]}."""
    try:
        resp = client.post(f"{SAM3_URL}/segment", json={"image": image, "prompts": prompts, "mask_threshold": 0.3}, timeout=SAM3_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="sam3 segment timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"sam3 segment unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"sam3 segment {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def fetch_semantic_order(client: httpx.Client, image: str, sections: list[dict], subject: str = "person",
                         decor_prompts: list[str] | None = None, use_section_color: bool = False,
                         max_sections: int = 0) -> dict:
    """Call sam3 /segment_semantic_order with default params; returns {width, height, elapsed_ms, results}."""
    body = {"image": image, "group_list": [{"id": 0, "section_list": []}, {"id": 1, "section_list": sections}],
            "subject": subject, "use_section_color": use_section_color}
    if decor_prompts:
        body["decor_prompts"] = decor_prompts
    if max_sections > 0:
        body["max_sections_per_group"] = max_sections
    try:
        resp = client.post(f"{SAM3_URL}/segment_semantic_order", json=body, timeout=SAM3_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="sam3 segment_semantic_order timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"sam3 segment_semantic_order unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502,
                            detail=f"sam3 segment_semantic_order {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def _semantic_person_groups(client: httpx.Client, image: str,
                            sections_by_key: dict[str, list[dict]], subject: str = "person",
                            decor_prompts: list[str] | None = None,
                            use_section_color: bool = False, max_sections: int = 0) -> dict[str, list[dict]]:
    """Inner color groups of each person entry in sam3 semantic order (face, glasses/earrings, hair, headwear,
    body top to bottom, rest). All persons go in one call; a returned group holding several persons is split
    into one same-color group per person, keeping the returned order. A group's color is its largest section's.
    subject="animal" does the same for animal entries (face, ears, head fur, head decor, body top to bottom)."""
    flat = [(key, section) for key, sections in sections_by_key.items() for section in sections]
    payload = [{"path": section.get("path") or "", "label_pos": section.get("label_pos") or "",
                "delegate_color": section.get("delegate_color") or "", "maestro_index": i}
               for i, (_, section) in enumerate(flat)]
    results = fetch_semantic_order(client, image, payload, subject, decor_prompts,
                                   use_section_color, max_sections).get("results") or []

    def color_group(sections: list[dict]) -> dict:
        colored = [s for s in sections if s.get("delegate_color")]
        color = max(colored, key=lambda s: s.get("area") or 0)["delegate_color"] if colored else ""
        return {"delegate_color": color, "section_list": sections}

    out: dict[str, list[dict]] = {key: [] for key in sections_by_key}
    seen: set[int] = set()
    for group in results:
        split: dict[str, list[dict]] = {}
        for item in group.get("section_list") or []:
            index = item.get("maestro_index")
            if not isinstance(index, int) or not 0 <= index < len(flat) or index in seen:
                continue
            seen.add(index)
            key, section = flat[index]
            split.setdefault(key, []).append(section)
        for key, sections in split.items():
            out[key].append(color_group(sections))
    # Sections missing from the response go last, one group per person.
    missing: dict[str, list[dict]] = {}
    for index, (key, section) in enumerate(flat):
        if index not in seen:
            missing.setdefault(key, []).append(section)
    for key, sections in missing.items():
        out[key].append(color_group(sections))
    return out


def _tag_points(results: list[dict], points: list[tuple[float, float]], width: int,
                height: int) -> list[list[dict]]:
    """Give each result a `tag` (prompt, numbered as prompt_1, prompt_2... when a prompt has several masks)
    and return, per point, [{tag, prompt, score}] of every mask containing it sorted by score desc,
    [{DEFAULT_TAG, DEFAULT_TAG, None}] when none does."""
    counts: dict[str, int] = {}
    for r in results:
        counts[r["prompt"]] = counts.get(r["prompt"], 0) + 1
    seen: dict[str, int] = {}
    masks = []
    for r in results:
        prompt = r["prompt"]
        seen[prompt] = seen.get(prompt, 0) + 1
        r["tag"] = f"{prompt}_{seen[prompt]}" if counts[prompt] > 1 else prompt
        raster = rasterize_path(r.get("path") or "", width, height)
        if raster is not None and raster[2].any():
            masks.append((r.get("score"), r["tag"], prompt, raster))
    masks.sort(key=lambda m: -(m[0] or 0))

    tags = []
    for x, y in points:
        px, py = int(np.floor(x)), int(np.floor(y))
        hits = [{"tag": mask_tag, "prompt": prompt, "score": score}
                for score, mask_tag, prompt, (x0, y0, mask) in masks
                if 0 <= py - y0 < mask.shape[0] and 0 <= px - x0 < mask.shape[1] and mask[py - y0, px - x0]]
        tags.append(hits or [{"tag": DEFAULT_TAG, "prompt": DEFAULT_TAG, "score": None}])
    return tags


def _text_instances(path: str, width: int, height: int) -> list[dict]:
    """Split the hisam stroke path into one instance per disconnected component, top-to-bottom then left-to-right."""
    raster = rasterize_path(path or "", width, height)
    if raster is None:
        return []
    x0, y0, crop = raster
    mask = np.zeros((height, width), np.uint8)
    mask[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = []
    for i in range(1, count):
        if int(stats[i, cv2.CC_STAT_AREA]) < TEXT_MIN_AREA:
            continue
        inst_path = mask_to_svg_path((labels == i).astype(np.uint8), simplify=1.0, min_area=TEXT_MIN_AREA)
        if not inst_path:
            continue
        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        found.append({
            "prompt": TEXT_PROMPT,
            "score": None,
            "box": [left, top, left + int(stats[i, cv2.CC_STAT_WIDTH]), top + int(stats[i, cv2.CC_STAT_HEIGHT])],
            "path": inst_path,
            "top": top,
            "left": left,
        })
    found.sort(key=lambda item: (item.pop("top"), item.pop("left")))
    for index, item in enumerate(found, 1):
        item["tag"] = f"{TEXT_PROMPT}_{index}"
    return found


def _instance_matting(path: str, fg_mask: np.ndarray, threshold: float) -> tuple[str | None, float | None]:
    """Foreground when at least `threshold` of the instance pixels have mask value >= 128."""
    raster = rasterize_path(path or "", fg_mask.shape[1], fg_mask.shape[0])
    if raster is None:
        return None, None
    x0, y0, crop = raster
    area = int(crop.sum())
    if area == 0:
        return None, None
    region = fg_mask[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
    overlap = float(((region >= 128) & (crop > 0)).sum()) / area
    return ("foreground" if overlap >= threshold else "background"), round(overlap, 4)


def _point_in(raster, px: int, py: int) -> bool:
    if raster is None:
        return False
    x0, y0, mask = raster
    return 0 <= py - y0 < mask.shape[0] and 0 <= px - x0 < mask.shape[1] and bool(mask[py - y0, px - x0])


def _overlap_ratio(section_raster, instance_raster) -> float:
    """Share of the section mask that falls inside the instance mask."""
    if section_raster is None or instance_raster is None:
        return 0.0
    sx0, sy0, smask = section_raster
    ix0, iy0, imask = instance_raster
    area = int(smask.sum())
    if area == 0:
        return 0.0
    x0, y0 = max(sx0, ix0), max(sy0, iy0)
    x1 = min(sx0 + smask.shape[1], ix0 + imask.shape[1])
    y1 = min(sy0 + smask.shape[0], iy0 + imask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    section_part = smask[y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0].astype(bool)
    instance_part = imask[y0 - iy0:y1 - iy0, x0 - ix0:x1 - ix0].astype(bool)
    return float((section_part & instance_part).sum()) / area


def _config_sections(config: dict) -> list[dict]:
    return [section for group in config.get("group_list") or [] for section in group.get("section_list") or []]


def _attach_to_text(texts: list[tuple[dict, tuple]], sections: list[dict], width: int, height: int,
                    distance: int) -> list[dict]:
    """Sections with more than half their area within `distance` px of the text strokes (outlines, shadows)
    join the text instance whose halo covers most of them; returns the rest."""
    if not texts or distance <= 0:
        return sections
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * distance + 1, 2 * distance + 1))
    union = np.zeros((height, width), np.uint8)
    halos = []
    for instance, (x0, y0, mask) in texts:
        bx0, by0 = max(0, x0 - distance), max(0, y0 - distance)
        bx1, by1 = min(width, x0 + mask.shape[1] + distance), min(height, y0 + mask.shape[0] + distance)
        local = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        local[y0 - by0:y0 - by0 + mask.shape[0], x0 - bx0:x0 - bx0 + mask.shape[1]] = mask
        halo = cv2.dilate(local, kernel)
        union[by0:by1, bx0:bx1] |= halo
        halos.append((instance, (bx0, by0, halo)))
    rest = []
    for section in sections:
        raster = rasterize_path(section.get("path") or "", width, height)
        if _overlap_ratio(raster, (0, 0, union)) <= SECTION_HIT_RATIO:
            rest.append(section)
            continue
        max(halos, key=lambda halo: _overlap_ratio(raster, halo[1]))[0]["section_list"].append(section)
    return rest


def _fully_inside_box(raster, box: list[float]) -> bool:
    """True when every painted pixel of the section lies inside box [left, top, right, bottom)."""
    if raster is None or not box:
        return False
    x0, y0, crop = raster
    ys, xs = np.where(crop > 0)
    if len(xs) == 0:
        return False
    left, top, right, bottom = box
    return (x0 + int(xs.min()) >= left and x0 + int(xs.max()) < right
            and y0 + int(ys.min()) >= top and y0 + int(ys.max()) < bottom)


def _attach_other_in_text_bbox(instances: list[dict], width: int, height: int) -> None:
    """Give each text_N its stroke bbox; other sections entirely inside one bbox join that text."""
    texts = [instance for instance in instances if instance.get("prompt") == TEXT_PROMPT and instance.get("box")]
    if not texts:
        return
    claimed = []
    for instance in instances:
        if instance.get("prompt") != OTHER_PROMPT:
            continue
        kept = []
        for section in instance.get("section_list") or []:
            raster = rasterize_path(section.get("path") or "", width, height)
            containers = [text for text in texts if _fully_inside_box(raster, text["box"])]
            if not containers:
                kept.append(section)
                continue
            # Overlapping letter boxes: the smaller box is the tighter owner.
            owner = min(containers, key=lambda text: (
                (text["box"][2] - text["box"][0]) * (text["box"][3] - text["box"][1]), text.get("tag") or ""))
            claimed.append((owner, section))
        instance["section_list"] = kept
    for owner, section in claimed:
        owner["section_list"].append(section)


def _attach_other_in_words(instances: list[dict], word_paths: list[str], width: int, height: int) -> int:
    """Other sections with more than half their area inside the sam3 word masks (sides of 3D letters) join the
    text whose strokes are nearest to most of their pixels. Word masks with less than WORD_STROKE_RATIO of
    hisam strokes are ignored. Returns how many sections moved."""
    texts = [instance for instance in instances if instance.get("prompt") == TEXT_PROMPT]
    if not texts or not word_paths:
        return 0
    owners = np.zeros((height, width), np.int32)
    for index, text in enumerate(texts, 1):
        raster = rasterize_path(text.get("path") or "", width, height)
        if raster is not None:
            x0, y0, crop = raster
            owners[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]][crop > 0] = index
    words = np.zeros((height, width), np.uint8)
    for path in word_paths:
        raster = rasterize_path(path or "", width, height)
        if raster is None:
            continue
        x0, y0, crop = raster
        inside = crop > 0
        strokes = owners[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] > 0
        if inside.any() and strokes[inside].mean() >= WORD_STROKE_RATIO:
            words[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]][inside] = 1
    if not words.any():
        return 0
    # Label of the nearest stroke pixel for every pixel, then that stroke pixel's text.
    _, labels = cv2.distanceTransformWithLabels((owners == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    label_owner = np.zeros(int(labels.max()) + 1, np.int32)
    label_owner[labels[owners > 0]] = owners[owners > 0]
    moved = 0
    for instance in instances:
        if instance.get("prompt") != OTHER_PROMPT:
            continue
        kept = []
        for section in instance.get("section_list") or []:
            raster = rasterize_path(section.get("path") or "", width, height)
            if _overlap_ratio(raster, (0, 0, words)) <= SECTION_HIT_RATIO:
                kept.append(section)
                continue
            x0, y0, crop = raster
            nearest = label_owner[labels[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]][crop > 0]]
            texts[int(np.bincount(nearest).argmax()) - 1]["section_list"].append(section)
            moved += 1
        instance["section_list"] = kept
    return moved


def _tag_subject(sections: list[dict], subjects: list[tuple[dict, tuple]], ratio: float, width: int,
                 height: int) -> dict | None:
    """The person-*/animal-* instance holding more than `ratio` of the sections' total area, else None.
    When several do, the larger share wins, then person over animal."""
    inside, total = [0.0] * len(subjects), 0
    for section in sections:
        raster = rasterize_path(section.get("path") or "", width, height)
        area = int(raster[2].sum()) if raster is not None else 0
        total += area
        for i, (_, subject_raster) in enumerate(subjects):
            inside[i] += _overlap_ratio(raster, subject_raster) * area
    over = [(share / total, subject["prompt"].startswith("person-"), i)
            for i, (share, (subject, _)) in enumerate(zip(inside, subjects)) if total and share / total > ratio]
    return subjects[max(over)[2]][0] if over else None


def _assign_sections(instances: list[dict], sections: list[dict], width: int, height: int,
                     text_distance: int = 0, subject_tag_ratio: float = 0.5) -> list[dict]:
    """Assign each section to one instance; leftovers become other_1, other_2, ...

    A section hits an instance when its label_pos falls inside that instance's mask, or when more than
    half its area falls inside it. Text hits win over SAM3 hits; among SAM3 hits the highest score wins,
    then the larger overlap. Leftovers near the text strokes join the text first (_attach_to_text).

    Persons and animals take no part in these per-section hits. Each resulting tag, and each leftover
    section (a tag of its own), joins a subject as a whole when _tag_subject finds one.
    """
    rasters = [rasterize_path(instance.get("path") or "", width, height) for instance in instances]
    for instance in instances:
        instance["section_list"] = []
    leftovers = []
    for section in sections:
        point = _label_point(section.get("label_pos") or "")
        px, py = (int(np.floor(point[0])), int(np.floor(point[1]))) if point else (-1, -1)
        section_raster = rasterize_path(section.get("path") or "", width, height)
        hits = []
        for instance, raster in zip(instances, rasters):
            if (instance.get("prompt") or "").startswith(CATEGORY_PREFIXES):
                continue
            overlap = _overlap_ratio(section_raster, raster)
            if overlap > SECTION_HIT_RATIO or (point and _point_in(raster, px, py)):
                hits.append((instance, overlap))
        if not hits:
            leftovers.append(section)
            continue
        text_hits = [hit for hit in hits if hit[0].get("prompt") == TEXT_PROMPT]
        if text_hits:
            chosen = max(text_hits, key=lambda hit: hit[1])[0]
        else:
            chosen = max(hits, key=lambda hit: (hit[0].get("score") or 0, hit[1]))[0]
        chosen["section_list"].append(section)

    subjects = [(instance, raster) for instance, raster in zip(instances, rasters)
                if (instance.get("prompt") or "").startswith(CATEGORY_PREFIXES) and raster is not None]
    moves = [(_tag_subject(instance["section_list"], subjects, subject_tag_ratio, width, height), instance)
             for instance in instances if instance["section_list"]]
    for subject, instance in moves:
        if subject is not None:
            subject["section_list"].extend(instance["section_list"])
            instance["section_list"] = []
    # Before _attach_to_text, so text halos do not take sections lying on a subject.
    rest = []
    for section in leftovers:
        subject = _tag_subject([section], subjects, subject_tag_ratio, width, height)
        (rest if subject is None else subject["section_list"]).append(section)
    leftovers = rest
    texts = [(instance, raster) for instance, raster in zip(instances, rasters)
             if instance.get("prompt") == TEXT_PROMPT and raster is not None]
    leftovers = _attach_to_text(texts, leftovers, width, height, text_distance)

    others = []
    for index, section in enumerate(leftovers, 1):
        path = section.get("path") or ""
        raster = rasterize_path(path, width, height)
        box = None
        if raster is not None:
            x0, y0, crop = raster
            box = [x0, y0, x0 + crop.shape[1], y0 + crop.shape[0]]
        others.append({
            "tag": f"{OTHER_PROMPT}_{index}",
            "prompt": OTHER_PROMPT,
            "score": None,
            "box": box,
            "path": path,
            "section_list": [section],
        })
    instances.extend(others)
    return others


def _decor_owners(instances: list[dict], decor: list[str], width: int, height: int) -> dict[int, dict]:
    """{id(decor instance): animal instance} for decor masks touching an animal (DECOR_TOUCH_RATIO); with several
    animals in reach, the one with the most decor pixels near it."""
    worn = [i for i in instances if i["prompt"] in decor]
    if not worn:
        return {}
    distance = max(1, round(DECOR_TOUCH_RATIO * float(np.hypot(width, height))))
    kernel = np.ones((2 * distance + 1, 2 * distance + 1), np.uint8)
    near = []
    for animal in instances:
        raster = rasterize_path(animal.get("path") or "", width, height) \
            if animal["prompt"].startswith("animal-") else None
        if raster is None:
            continue
        x0, y0, crop = raster
        mask = np.zeros((height, width), np.uint8)
        mask[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        near.append((animal, (0, 0, cv2.dilate(mask, kernel))))
    owners = {}
    for instance in worn:
        raster = rasterize_path(instance.get("path") or "", width, height)
        shares = [_overlap_ratio(raster, zone) for _, zone in near]
        if shares and max(shares) > 0:
            owners[id(instance)] = near[int(np.argmax(shares))][0]
    return owners


def _instance_depth(path: str, depth: np.ndarray, inset: int = 2) -> float | None:
    """Median depth inside the instance path; inset 2px to avoid edge bleed. 1 = nearest."""
    raster = rasterize_path(path or "", depth.shape[1], depth.shape[0])
    if raster is None:
        return None
    x0, y0, mask = raster
    inner = mask.astype(bool)
    if inset > 0:
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=inset).astype(bool)
        if eroded.any():
            inner = eroded
    if not inner.any():
        return None
    return round(float(np.median(depth[y0:y0 + inner.shape[0], x0:x0 + inner.shape[1]][inner])), 4)


def _maestro_entry_key(instance: dict, merge_same_prompt: bool = True) -> str:
    """All text is one entry; other_* split by matting_type (None = background); SAM3 instances are one entry
    each, or with merge_same_prompt those of one prompt merge (foreground and background apart) except
    foreground animal-/person- instances."""
    prompt = instance.get("prompt") or ""
    if prompt == TEXT_PROMPT:
        return TEXT_KEY
    if prompt == OTHER_PROMPT:
        return f"{DEFAULT_TAG}_foreground" if instance.get("matting_type") == "foreground" else f"{DEFAULT_TAG}_background"
    if not merge_same_prompt:
        return instance["tag"]
    if instance.get("matting_type") != "foreground":
        return prompt
    return instance["tag"] if prompt.startswith(CATEGORY_PREFIXES) else f"{prompt}_foreground"


def _depth_cluster_keys(members: list[dict], base: str, delta: float) -> dict[int, str]:
    """Walking near to far, a cluster takes every instance within `delta` of its nearest member; instances
    without depth share a last cluster. Returns {id(instance): f"{base}_{n}"}."""
    keys: dict[int, str] = {}
    cluster, anchor = 0, None
    for instance in sorted(members, key=lambda i: _near_first(i.get("depth"))):
        value = instance.get("depth")
        if cluster == 0 or (value is None) != (anchor is None) or (value is not None and anchor - value > delta):
            cluster += 1
            anchor = value
        keys[id(instance)] = f"{base}_{cluster}"
    return keys


def _merge_in_order(color_groups: list[dict], threshold: float, dark_l: float,
                    dark_threshold: float, max_sections: int = 0) -> list[dict]:
    """Merge similar colors across already ordered groups: walking in order, a group joins the closest earlier
    group under the threshold (dark rule as in _merge_color), so the merged group stays where that color first
    appears and keeps its color. Groups without a color are kept as they are. With max_sections > 0 a group
    only joins one it fits into without exceeding that many sections."""
    reps: list[tuple[np.ndarray, dict]] = []
    kept = []
    for group in color_groups:
        if not group.get("delegate_color"):
            kept.append(group)
            continue
        color = _rgb_to_lab([hex_to_rgb(group["delegate_color"])])[0]
        target, best = None, None
        for rep_lab, rep_group in reps:
            if max_sections > 0 and len(rep_group["section_list"]) + len(group["section_list"]) > max_sections:
                continue
            limit = max(threshold, dark_threshold) if color[0] < dark_l and rep_lab[0] < dark_l else threshold
            dist = float(_delta_e2000(color[None, :], rep_lab[None, :])[0])
            if dist < limit and (best is None or dist < best):
                target, best = rep_group, dist
        if target is None:
            reps.append((color, group))
            kept.append(group)
        else:
            target["section_list"].extend(group["section_list"])
    return kept


def _merge_background_bands(ranked: list[tuple], band_delta: float, threshold: float, dark_l: float,
                            dark_threshold: float, background_tier: int = 3, max_sections: int = 0) -> None:
    """Merge similar colors across background entries (already near to far) of one depth band.

    Walking near to far, a band takes every entry within band_delta of its nearest entry. Inside a band a color
    group joins the closest earlier group under the threshold (dark rule as in _merge_color), so the merged group
    stays where that color first appears. color_groups lists in `ranked` are edited in place.
    background_tier is 3 by default, or 4 when foreground_subject_priority inserts an animal tier.
    With max_sections > 0 a group only joins one it fits into without exceeding that many sections.
    """
    reps: list[tuple[np.ndarray, dict]] = []
    started, anchor = False, None
    for rank, _, _, _, depth, color_groups in ranked:
        if rank[0] != background_tier:
            continue
        if not started or (depth is None) != (anchor is None) or (depth is not None and anchor - depth > band_delta):
            started, anchor, reps = True, depth, []
        kept = []
        for group in color_groups:
            if not group.get("delegate_color"):
                kept.append(group)
                continue
            color = _rgb_to_lab([hex_to_rgb(group["delegate_color"])])[0]
            target, best = None, None
            for rep_lab, rep_group in reps:
                if max_sections > 0 and len(rep_group["section_list"]) + len(group["section_list"]) > max_sections:
                    continue
                limit = max(threshold, dark_threshold) if color[0] < dark_l and rep_lab[0] < dark_l else threshold
                dist = float(_delta_e2000(color[None, :], rep_lab[None, :])[0])
                if dist < limit and (best is None or dist < best):
                    target, best = rep_group, dist
            if target is None:
                reps.append((color, group))
                kept.append(group)
            else:
                target["section_list"].extend(group["section_list"])
        color_groups[:] = kept


def _maestro_rank(key: str, prompt: str, matting_type: str | None, depth: float | None,
                  image_type: str | None, foreground_subject_priority: bool = True) -> tuple[int, float]:
    """Foreground person-* first, then foreground animal-*, each near to far. Other foreground follows,
    then text, then background. qwen type text still puts the text entry first. Background stays tier 3
    when foreground_subject_priority is false, and tier 4 when it is true."""
    if image_type == "text" and key == TEXT_KEY:
        return 0, _near_first(depth)
    if foreground_subject_priority and image_type != "text":
        if matting_type == "foreground" and prompt.startswith("person-"):
            return 0, _near_first(depth)
        if matting_type == "foreground" and prompt.startswith("animal-"):
            return 1, _near_first(depth)
    elif not foreground_subject_priority and image_type in ("person", "animal") and \
            prompt.startswith(f"{image_type}-"):
        return 0, _near_first(depth)
    if key == TEXT_KEY:
        return (3 if foreground_subject_priority else 2), 0.0
    if matting_type == "foreground":
        return (2 if foreground_subject_priority else 1), _near_first(depth)
    return (4 if foreground_subject_priority else 3), _near_first(depth)


@app.get("/health")
def health():
    return {"status": "ok", "depth_url": DEPTH_URL, "qwen3vl_url": QWEN3VL_URL, "hisam_url": HISAM_URL,
            "birefnet_url": BIREFNET_URL, "sam3_url": SAM3_URL}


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
    qwenvl_start = time.time()
    qwenvl_config = fetch_qwenvl_sections(request.app.state.client, req.image, req.qwenvl_max_new_tokens)
    qwenvl_ms = int((time.time() - qwenvl_start) * 1000)
    try:
        config = PaintConfig.model_validate(depth_config)
    except ValidationError as e:
        raise HTTPException(status_code=502, detail=f"depth_sections returned an invalid config: {e}") from e

    # Each section's label_pos is its hit point; sections without a valid one get is_text/mattingType None.
    label_points = [_label_point(s.label_pos) for g in config.group_list for s in g.section_list]
    valid_points = [p for p in label_points if p]
    hisam_start = time.time()
    hisam_config = fetch_hisam_sections(request.app.state.client, req.image, valid_points)
    hisam_ms = int((time.time() - hisam_start) * 1000)
    hit_iter = iter(hisam_config.get("hits") or [])
    is_text = [next(hit_iter, None) if p else None for p in label_points]
    birefnet_start = time.time()
    birefnet_config = fetch_birefnet_sections(request.app.state.client, req.image, valid_points)
    birefnet_ms = int((time.time() - birefnet_start) * 1000)
    type_iter = iter(birefnet_config.get("types") or [])
    matting_types = [next(type_iter, None) if p else None for p in label_points]
    # qwen's objects are the sam3 prompts; sam3 rejects an empty prompt list, so skip it (all points get DEFAULT_TAG).
    # sam3 gets the bare name (dog) and its results are renamed back to qwen's (animal-dog), so tags keep the prefix.
    object_names: dict[str, str] = {}
    for name in qwenvl_config.get("objects") or []:
        object_names.setdefault(_strip_category(name), name)
    prompts = list(object_names)
    sam3_start = time.time()
    sam3_config = fetch_sam3_sections(request.app.state.client, req.image, prompts) if prompts else {
        "width": image.width, "height": image.height, "elapsed_ms": 0, "results": []}
    sam3_ms = int((time.time() - sam3_start) * 1000)
    for result in sam3_config.get("results") or []:
        result["prompt"] = object_names.get(result["prompt"], result["prompt"])
    tag_iter = iter(_tag_points(sam3_config.get("results") or [], valid_points, image.width, image.height))
    tags = [next(tag_iter, None) if p else None for p in label_points]
    section_index = 0

    sampler = Sampler(np.asarray(image), req.sampling, req.inset, req.trim_dark, req.trim_bright)
    raw_groups = depth_config["group_list"]
    # Output always starts with exactly one empty head group: reuse the input's if it has one.
    head_given = not config.group_list[0].section_list
    groups = [raw_groups[0] if head_given else {
        "id": 0,
        "delegate_color": '',
        "section_list": [],
    }]
    group_tag_map: dict[str, list[dict]] = {}
    for index, (group, raw_group) in enumerate(zip(config.group_list, raw_groups)):
        if index == 0 and head_given:
            continue
        # Other groups without sections are kept unchanged in place.
        if not group.section_list:
            groups.append(raw_group)
            continue
        for section, raw_section in zip(group.section_list, raw_group.get("section_list") or []):
            section_data = {
                **raw_section,
                "is_text": is_text[section_index],
                "matting_type": matting_types[section_index],
                "tag": tags[section_index],
                "area": section_area(section.path, image.width, image.height),
                "delegate_color": sampler.sample(section.path, section.label_pos),
            }
            group_tag_map.setdefault(_group_key(section_data), []).append(section_data)
            section_index += 1

    # Instances of one prompt (flower_1, flower_2...) merge into one entry keyed by the prompt, foreground and
    # background separately; foreground animal-/person- instances (two dogs), text and other_* stay as they are.
    merged_tag_map: dict[str, list[dict]] = {}
    for key, section_list in group_tag_map.items():
        top = section_list[0]["tag"]
        if key != TEXT_KEY and top and top[0]["tag"] == key:
            prompt = top[0]["prompt"]
            if _summarize_sections(section_list)[0] != "foreground":
                key = prompt
            elif not prompt.startswith(CATEGORY_PREFIXES):
                key = f"{prompt}_foreground"
        merged_tag_map.setdefault(key, []).extend(section_list)

    # Small other_* sections join the nearest same-tier instance (foreground to foreground, background to
    # background); color merging below then puts them in a matching color group or a new one.
    other_tiers = {f"{DEFAULT_TAG}_foreground": 0, f"{DEFAULT_TAG}_background": 2}
    instances = {key: (_entry_rank(key, *_summarize_sections(section_list))[0], section_list)
                 for key, section_list in merged_tag_map.items() if key != TEXT_KEY and key not in other_tiers}
    others = [(tier, s) for key, tier in other_tiers.items() for s in merged_tag_map.pop(key, [])]
    for tier, section in _attach_to_neighbors(instances, others, image.width, image.height,
                                              req.other_merge_distance,
                                              req.other_merge_max_area * image.width * image.height):
        key = next(k for k, t in other_tiers.items() if t == tier)
        merged_tag_map.setdefault(key, []).append(section)
    color_groups = {key: _merge_color(section_list, req.color_merge_delta_e, req.dark_l_max, req.dark_delta_e)
                    for key, section_list in merged_tag_map.items()}

    # other_* mixes fragments from everywhere, so each of its color groups is ranked on its own depth
    # instead of as one block.
    entries = []
    for key, entry_groups in color_groups.items():
        units = [[g] for g in entry_groups] if key.startswith(f"{DEFAULT_TAG}_") else [entry_groups]
        for unit in units:
            entries.append((_entry_rank(key, *_summarize_sections([s for g in unit for s in g["section_list"]])), unit))
    ranked = sorted(entries, key=lambda item: item[0])
    merged = []
    for (tier, _), entry_groups in ranked:
        # Color groups inside a background entry also go near to far.
        if tier == 2:
            entry_groups = sorted(entry_groups, key=lambda g: _near_first(_summarize_sections(g["section_list"])[1]))
        merged.extend(entry_groups)
    groups.extend({"id": group_id, **g} for group_id, g in enumerate(merged, 1))

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("main %dx%d sampling=%s sections=%d empty=%d objects=%d text=%d foreground=%d masks=%d untagged=%d "
                "depth=%dms qwenvl=%dms hisam=%dms birefnet=%dms sam3=%dms total=%dms",
                image.width, image.height, req.sampling, section_index,
                sum(bool(g.get("section_list")) and not g.get("delegate_color") for g in groups),
                len(qwenvl_config.get("objects") or []), sum(bool(t) for t in is_text),
                matting_types.count("foreground"), len(sam3_config.get("results") or []),
                sum(bool(t) and t[0]["tag"] == DEFAULT_TAG for t in tags),
                depth_ms, qwenvl_ms, hisam_ms, birefnet_ms, sam3_ms, elapsed_ms)
    return {
        **depth_config,
        "group_list": groups,
        "qwenvl_config": qwenvl_config,
        "hisam_config": hisam_config,
        "birefnet_config": birefnet_config,
        "sam3_config": sam3_config,
        "birefnet_config": birefnet_config,
        "sam3_config": sam3_config
    }


@app.post("/maestro")
def maestro(req: MainRequest, request: Request):
    """Find object instances in the image. Same request as /main."""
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
    qwenvl_config = fetch_qwenvl_sections(request.app.state.client, req.image, req.qwenvl_max_new_tokens)
    qwenvl_ms = int((time.time() - start) * 1000)
    # qwen lists each class once; sam3 turns those names into instance masks.
    # sam3 gets the bare name (dog) and results are renamed back to qwen's (animal-dog).
    object_names: dict[str, str] = {}
    for name in qwenvl_config.get("objects") or []:
        object_names.setdefault(_strip_category(name), name)
    decor_start = time.time()
    animal_decor = fetch_animal_decor(request.app.state.client, req.image, req.qwenvl_max_new_tokens) \
        if req.animal_decor and any(name.startswith("animal-") for name in object_names.values()) else []
    # A decor name may also be a listed object (wreath), but never an animal, a person or the text.
    animal_decor = [name for name in animal_decor
                    if name != TEXT_PROMPT and not object_names.get(name, "").startswith(CATEGORY_PREFIXES)]
    decor_ms = int((time.time() - decor_start) * 1000)
    prompts = [name for name in dict.fromkeys([*object_names, *animal_decor]) if name != TEXT_PROMPT]
    if req.text_word_attach and WORD_PROMPT not in prompts:
        prompts.append(WORD_PROMPT)
    sam3_start = time.time()
    sam3_config = fetch_sam3_sections(request.app.state.client, req.image, prompts) if prompts else {
        "width": image.width, "height": image.height, "elapsed_ms": 0, "results": []}
    sam3_ms = int((time.time() - sam3_start) * 1000)
    results = sam3_config.get("results") or []
    # Word masks only extend the hisam text (_attach_other_in_words), they are never instances of their own.
    word_paths = []
    if req.text_word_attach:
        word_paths = [result.get("path") or "" for result in results if result["prompt"] == WORD_PROMPT]
        results = [result for result in results if result["prompt"] != WORD_PROMPT]
    for result in results:
        result["prompt"] = object_names.get(result["prompt"], result["prompt"])
    counts: dict[str, int] = {}
    for result in results:
        counts[result["prompt"]] = counts.get(result["prompt"], 0) + 1
    seen: dict[str, int] = {}
    instances = []
    for result in results:
        prompt = result["prompt"]
        seen[prompt] = seen.get(prompt, 0) + 1
        instances.append({
            "tag": f"{prompt}_{seen[prompt]}" if counts[prompt] > 1 else prompt,
            "prompt": prompt,
            "score": result.get("score"),
            "box": result.get("box"),
            "path": result.get("path"),
        })
    # Decor away from every animal is kept only when qwen also listed it as an object.
    decor_owners = _decor_owners(instances, animal_decor, image.width, image.height)
    instances = [i for i in instances
                 if id(i) in decor_owners or i["prompt"] not in animal_decor or i["prompt"] in object_names]

    hisam_start = time.time()
    hisam_config = fetch_hisam_sections(request.app.state.client, req.image, [])
    hisam_ms = int((time.time() - hisam_start) * 1000)
    text_instances = _text_instances(hisam_config.get("path") or "", image.width, image.height)
    instances.extend(text_instances)
    other_instances = _assign_sections(
        instances, _config_sections(req.config), image.width, image.height, req.text_attach_distance,
        req.subject_tag_ratio)
    # Worn decor the tag rule left alone (a wreath outside the dog's mask) joins the animal it touches.
    for instance in instances:
        owner = decor_owners.get(id(instance))
        if owner is not None:
            owner["section_list"].extend(instance["section_list"])
            instance["section_list"] = []
    if req.text_bbox_attach:
        _attach_other_in_text_bbox(instances, image.width, image.height)
    word_attached = _attach_other_in_words(instances, word_paths, image.width, image.height)

    birefnet_start = time.time()
    birefnet_mask = fetch_birefnet_mask(request.app.state.client, req.image)
    birefnet_ms = int((time.time() - birefnet_start) * 1000)
    fg_mask = _decode_mask(birefnet_mask.get("mask") or "", image.width, image.height)
    for instance in instances:
        instance["matting_type"], instance["matting_overlap"] = _instance_matting(
            instance.get("path") or "", fg_mask, req.matting_overlap)

    depth_start = time.time()
    depth_map = fetch_depth_map(request.app.state.client, req.image, req.depth_input_size)
    depth_ms = int((time.time() - depth_start) * 1000)
    depth = _decode_depth(depth_map.get("depth") or "", image.width, image.height)
    for instance in instances:
        instance["depth"] = _instance_depth(instance.get("path") or "", depth)

    # Depth clusters before color merging: other_* (foreground and background apart, other_depth_delta) and,
    # with merge_same_prompt, background instances of one prompt (prompt_depth_delta).
    buckets: dict[str, list[dict]] = {}
    for instance in instances:
        if not instance["section_list"]:
            continue
        key = _maestro_entry_key(instance, req.merge_same_prompt)
        if instance.get("prompt") == OTHER_PROMPT or (
                req.merge_same_prompt and key != TEXT_KEY and key == instance.get("prompt")
                and instance.get("matting_type") != "foreground"):
            buckets.setdefault(key, []).append(instance)
    cluster_keys: dict[int, str] = {}
    for key, members in buckets.items():
        if members[0].get("prompt") == OTHER_PROMPT:
            cluster_keys.update(_depth_cluster_keys(members, key, req.other_depth_delta))
        else:
            cluster_keys.update(_depth_cluster_keys(members, f"{key}_background", req.prompt_depth_delta))

    # Instances merge into entries; each entry's sections merge by color.
    sampler = Sampler(np.asarray(image), req.sampling, req.inset, req.trim_dark, req.trim_bright)
    entries: dict[str, dict] = {}
    tops: dict[int, tuple[float, float]] = {}
    boxes: dict[int, np.ndarray] = {}
    originals: dict[int, dict] = {}
    for instance in instances:
        if not instance["section_list"]:
            continue
        key = cluster_keys.get(id(instance)) or _maestro_entry_key(instance, req.merge_same_prompt)
        entry = entries.setdefault(key, {"prompt": instance.get("prompt") or "", "tags": [], "weights": [], "sections": []})
        instance_area = 0
        for section in instance["section_list"]:
            path = section.get("path") or ""
            raster = rasterize_path(path, image.width, image.height)
            area = int(raster[2].sum()) if raster is not None else 0
            instance_area += area
            section_data = {
                **section,
                "tag": instance["tag"],
                "area": area,
                "delegate_color": sampler.sample(path, section.get("label_pos") or ""),
            }
            tops[id(section_data)] = (raster[1], raster[0]) if raster is not None else (float("inf"), float("inf"))
            boxes[id(section_data)] = np.array(
                [raster[0], raster[1], raster[0] + raster[2].shape[1], raster[1] + raster[2].shape[0]]
                if raster is not None else [0, 0, image.width, image.height], np.float32)
            originals[id(section_data)] = section
            entry["sections"].append(section_data)
        entry["tags"].append(instance["tag"])
        # Entry depth/matting: instance values weighted by the area of the sections they own.
        entry["weights"].append(
            {"depth": instance.get("depth"), "matting_type": instance.get("matting_type"), "area": instance_area})

    image_type = qwenvl_config.get("type")
    summaries = {key: _summarize_sections(entry["weights"]) for key, entry in entries.items()}
    # Foreground person entries, and with animal_semantic_order foreground animal entries, take their inner
    # groups and order from sam3 semantic order, one call per kind; others merge here.
    person_keys = [key for key, entry in entries.items()
                   if entry["prompt"].startswith("person-") and summaries[key][0] == "foreground"]
    animal_keys = [key for key, entry in entries.items()
                   if req.animal_semantic_order and entry["prompt"].startswith("animal-")
                   and summaries[key][0] == "foreground"]
    semantic_start = time.time()
    semantic_groups = _semantic_person_groups(
        request.app.state.client, req.image, {key: entries[key]["sections"] for key in person_keys},
        use_section_color=req.semantic_section_color, max_sections=req.max_sections_per_group) \
        if person_keys else {}
    if animal_keys:
        semantic_groups.update(_semantic_person_groups(
            request.app.state.client, req.image, {key: entries[key]["sections"] for key in animal_keys},
            "animal", animal_decor, req.semantic_section_color, req.max_sections_per_group))
    semantic_ms = int((time.time() - semantic_start) * 1000)
    ranked = []
    section_entry: dict[int, str] = {}
    background_tier = 4 if req.foreground_subject_priority else 3
    for key, entry in entries.items():
        matting_type, entry_depth = summaries[key]
        rank = _maestro_rank(key, entry["prompt"], matting_type, entry_depth, image_type,
                             req.foreground_subject_priority)
        threshold = req.background_delta_e if rank[0] == background_tier or key == TEXT_KEY else req.color_merge_delta_e
        if key in semantic_groups:
            color_groups = _merge_in_order(semantic_groups[key], threshold, req.dark_l_max, req.maestro_dark_delta_e,
                                           req.max_sections_per_group) \
                if req.person_merge_in_order and key in person_keys else semantic_groups[key]
            color_groups = _cap_color_groups(color_groups, req.max_sections_per_group, threshold, req.dark_l_max,
                                             req.maestro_dark_delta_e, boxes)
        else:
            color_groups = _merge_color(entry["sections"], threshold, req.dark_l_max, req.maestro_dark_delta_e)
            if key == TEXT_KEY:
                color_groups = _split_text_ygap(color_groups, boxes)
            color_groups = _cap_color_groups(color_groups, req.max_sections_per_group, threshold, req.dark_l_max,
                                             req.maestro_dark_delta_e, boxes)
            if key == TEXT_KEY:
                color_groups.sort(key=lambda g: min(tops[id(s)] for s in g["section_list"]))
            else:
                color_groups.sort(key=lambda g: -sum(s["area"] for s in g["section_list"]))
        ranked.append((rank, key, entry["tags"], matting_type, entry_depth, color_groups))
        section_entry.update((id(s), key) for s in entry["sections"])
    ranked.sort(key=lambda item: item[0])
    _merge_background_bands(ranked, req.background_band_delta, req.background_delta_e,
                            req.dark_l_max, req.maestro_dark_delta_e, background_tier, req.max_sections_per_group)

    # Output always starts with exactly one empty head group: reuse the input's if it has one.
    head_given = not config.group_list[0].section_list
    group_list = [req.config["group_list"][0] if head_given else {"id": 0, "delegate_color": "", "section_list": []}]
    ordered = [color_group for *_, color_groups in ranked for color_group in color_groups]
    small = small_paths(req.config) if req.small_region_rules else set()
    if small:
        def is_small(section: dict) -> bool:
            return normalize_path(section.get("path")) in small

        apply_small_region_rules(ordered, is_small, boxes, section_entry,
                                 ADJACENT_GAP_RATIO * float(np.hypot(image.width, image.height)),
                                 max_sections=req.max_sections_per_group)
        if req.debug:
            for color_group in ordered:
                for s in color_group["section_list"]:
                    s["small"] = is_small(s)
    # A band-merged group lists every entry that has sections in it.
    entry_groups: dict[str, list[int]] = {}
    for color_group in ordered:
        for key in dict.fromkeys(section_entry[id(s)] for s in color_group["section_list"]):
            entry_groups.setdefault(key, []).append(len(group_list))
        if not req.debug:
            color_group = {**color_group,
                           "section_list": [originals[id(s)] for s in color_group["section_list"]]}
        group_list.append({"id": len(group_list), **color_group})
    entry_list = [{"key": key, "tags": tags, "matting_type": matting_type, "depth": entry_depth,
                   "priority": rank[0] == 0 or (req.foreground_subject_priority and image_type != "text"
                                                and rank[0] == 1),
                   "group_ids": entry_groups.get(key, [])}
                  for rank, key, tags, matting_type, entry_depth, _ in ranked]

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("maestro %dx%d type=%s objects=%d instances=%d text=%d word_attached=%d other=%d foreground=%d entries=%d groups=%d "
                "small=%d persons=%d animals=%d decor=%d qwenvl=%dms decor_qwenvl=%dms sam3=%dms hisam=%dms birefnet=%dms depth=%dms semantic=%dms total=%dms",
                image.width, image.height, image_type, len(qwenvl_config.get("objects") or []), len(instances),
                len(text_instances), word_attached, len(other_instances),
                sum(i.get("matting_type") == "foreground" for i in instances), len(entry_list), len(group_list) - 1,
                len(small), len(person_keys), len(animal_keys), len(animal_decor), qwenvl_ms, decor_ms, sam3_ms,
                hisam_ms, birefnet_ms, depth_ms, semantic_ms, elapsed_ms)

    if not req.debug:
        return {**req.config, "group_list": group_list}
    return {
        **req.config,
        "group_list": group_list,
        "qwenvl_config": qwenvl_config,
        "animal_decor": animal_decor,
        "instances": instances,
        "entries": entry_list,
        "birefnet_mask": birefnet_mask,
        "depth_map": depth_map,
    }