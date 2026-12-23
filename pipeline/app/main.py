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
from .svg_raster import rasterize_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("pipeline")

# DEPTH_URL = os.environ.get("DEPTH_URL", "http://depth-anything-v2-api:8000").rstrip("/")
# QWEN3VL_URL = os.environ.get("QWEN3VL_URL", "http://qwen3-vl-api:8000").rstrip("/")
# HISAM_URL = os.environ.get("HISAM_URL", "http://hisam-api:8000").rstrip("/")
# BIREFNET_URL = os.environ.get("BIREFNET_URL", "http://birefnet-api:8000").rstrip("/")
# SAM3_URL = os.environ.get("SAM3_URL", "http://sam3-api:8000").rstrip("/")
DEPTH_URL = os.environ.get("DEPTH_URL", "http://192.168.1.106:32104").rstrip("/")
QWEN3VL_URL = os.environ.get("QWEN3VL_URL", "http://192.168.1.106:32106").rstrip("/")
HISAM_URL = os.environ.get("HISAM_URL", "http://192.168.1.106:32103").rstrip("/")
BIREFNET_URL = os.environ.get("BIREFNET_URL", "http://192.168.1.106:32101").rstrip("/")
SAM3_URL = os.environ.get("SAM3_URL", "http://192.168.1.106:32100").rstrip("/")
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


def _strip_category(name: str) -> str:
    for prefix in CATEGORY_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):]
    return name


def fetch_sam3_sections(client: httpx.Client, image: str, prompts: list[str]) -> dict:
    """Call sam3 /segment with default params; returns {width, height, elapsed_ms, results: [{prompt, score, box, path}]}."""
    try:
        resp = client.post(f"{SAM3_URL}/segment", json={"image": image, "prompts": prompts}, timeout=SAM3_TIMEOUT)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="sam3 segment timed out") from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"sam3 segment unreachable: {e}") from e
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"sam3 segment {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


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
