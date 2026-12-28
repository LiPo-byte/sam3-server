"""语义排序：头部（脸 → 眼镜/耳环 → 头发 → 其余头部装饰）→ 身体（皮肤/其余装饰/穿戴从上到下）→ 其它 → 背景。

- 语义不同的区块即使同色也不进一组；身体（颈/肩/手臂…）先归一个桶，再按颜色弱合并
- 身体/穿戴/其它/背景合并时要求空间相邻，避免一组散在图的两头
- 阶段内就近接力排序，下一阶段从离上一阶段末组最近的组开始
- 其它/背景绕人物中心按扇区顺（逆）时针推进，同一扇区涂完再走下一个，不在角落留空缺

与 /segment_order 完全独立，只共用模型和取色、栅格化工具。
"""
import base64
import binascii
import io
import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Annotated, Callable, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .color import _delta_e2000, _region_color_stats, _rgb_to_lab, _to_hex
from .path_area import path_area
from .svg_path import mask_to_svg_path
from .svg_raster import rasterize_path

logger = logging.getLogger("sam3")

# 归类优先级：五官/耳朵 + 装饰 > 脸部皮肤 > 头发 > 穿戴 > 身体 > 背景（见 _assign_tiers）；
# 五官/耳朵 + 装饰同一档取最佳匹配（眼睛常压在眼镜 mask 里，见 _assign），其余档取列表里第一个覆盖率达标的 prompt，所以具体词放前面
DEFAULT_STAGE_PROMPTS = {
    "decor": ["hat", "headband", "glasses", "earring", "necklace", "jewelry"],
    "face": ["eyes", "eyebrows", "nose", "mouth", "ear", "face"],
    "hair": ["hair"],
    "apparel": ["shoe", "bag", "clothing"],
    "body": ["person"],
    "background": ["background"],
}
# subject=animal：头部毛发/鬃毛放在 hair 阶段；装饰每张图都不同，由调用方用 decor_prompts 传入；
# 没命中的区块都算身体毛发（见 segment_semantic_order），所以不查 body/background
ANIMAL_STAGE_PROMPTS = {
    "decor": [],
    "face": ["eyes", "nose", "mouth", "ear", "face"],
    "hair": ["mane", "head"],
    "apparel": [],
    "body": [],
    "background": [],
}
# subject=animal：颜色相似度 >= 此值（ΔE <= 3）时不纯区块也能合并，如一只带高光、一只不带的两只角
ANIMAL_IMPURE_SIMILARITY = 0.97
# subject=animal：装饰合并的距离上限 = merge_gap_ratio × 此值；一件装饰上的同色花纹常被隔开，比身体放宽
ANIMAL_DECOR_GAP_SCALE = 2
ASSIGN_ORDER = ["decor", "face", "hair", "apparel", "body", "background"]
# 排序：头部（脸 → 眼镜/耳环 → 头发 → 其余头部装饰）→ 身体（皮肤/其余装饰/穿戴混排，水平条带从上往下）→ other → background
# 没识别到脸时，按细类判断哪些装饰属于头部
HEAD_DECOR_LABELS = frozenset({"hat", "headband", "glasses", "earring"})
# 头部装饰里贴着脸的，排在头发前面；帽子、发箍等仍排在头发后面
FACE_DECOR_LABELS = frozenset({"glasses", "earring"})
PERSON_STAGES = frozenset({"face", "hair", "decor", "body", "apparel"})
# 这些阶段绕人物中心按扇区顺/逆时针推进，扇区内再就近接力
SWEEP_STAGES = ("other", "background")
# 脸部皮肤：优先级低于装饰，否则压在脸上的眼镜、耳环会被归进脸
FACE_SKIN_PROMPT = "face"
# 脸部分桶：眼、眉各自成桶（左右成对用更松的阈值），鼻/嘴/耳并入脸部肤色桶
FACE_BUCKET = {"eyes": "eyes", "eyebrows": "eyebrows", "nose": "face", "mouth": "face", "ear": "face", "face": "face"}
PAIR_BUCKETS = frozenset({"eyes", "eyebrows"})
# 这些阶段按细类分桶：帽子和耳环同色也不合并
PER_LABEL_STAGES = frozenset({"decor", "apparel"})
# 这些阶段合并要求空间相邻；脸/头发/装饰本身紧凑或天然成对（左右耳环），不加约束
SPATIAL_MERGE_STAGES = frozenset({"body", "apparel", "other", "background"})
# 小区块首尾约束（与 cvat serializers 提交校验对齐，位置从 1 起，不含首个空组）：
# 有色组 >= EDGE_MIN_GROUPS 才生效；含小区块的组不进前/后 EDGE_NO_SMALL 个，且不连续超过 MAX_SMALL_RUN 个；
# 前/后 EDGE_SPAN 个组的 section 数不超过 EDGE_MAX_SECTIONS
EDGE_MIN_GROUPS = 12
EDGE_NO_SMALL = 5
MAX_SMALL_RUN = 2
EDGE_SPAN = 10
EDGE_MAX_SECTIONS = 10


class SemanticOrderSection(BaseModel):
    """Any extra field (id, sort_index...) is passed through unchanged."""
    model_config = ConfigDict(extra="allow")
    path: str = ""
    label_pos: str = ""


class SemanticOrderGroup(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: int | str | None = None
    delegate_color: str | None = None
    section_list: list[SemanticOrderSection] = Field(default_factory=list)


class SemanticOrderRequest(BaseModel):
    image: str = Field(..., description="base64 encoded image, section paths use its pixel coordinates")
    group_list: list[SemanticOrderGroup] = Field(..., min_length=1)
    subject: Literal["person", "animal"] = Field(
        "person",
        description="person：人物顺序；animal：传入的区块都视为动物及其装饰，顺序为 五官/脸 → 耳朵 → 头部毛发 → 头部装饰 → "
                    "身体毛发和身上装饰从上到下，装饰词用 decor_prompts 传入，不传则不区分装饰")
    threshold: float = Field(0.5, ge=0, le=1)
    mask_threshold: float = Field(0.5, ge=0, le=1)
    coverage_ratio: float = Field(
        0.5, ge=0, le=1,
        description="区块落在某个 prompt mask 内的面积占比 >= 此值才算命中；路径栅格化失败时退回 label_pos 圆心判断")
    nested_coverage_ratio: float = Field(
        0.3, ge=0, le=1,
        description="五官/装饰档已有 prompt 命中时，覆盖率 >= 此值的其它 prompt 也参与比较，取 mask 面积最小（最具体）的；"
                    "用于眼睛落在眼镜 mask 里但 eyes mask 偏小的情况")
    color_similarity: float = Field(
        0.9, ge=0, le=1,
        description="同一桶内相近色合并阈值，1 - ΔE2000/100；0.9 约等于 ΔE<=10；1 表示只合并 hex 全等")
    pair_color_similarity: float = Field(
        0.8, ge=0, le=1, description="眼/眉桶的合并阈值，更松，左右眼、左右眉更容易并成一组")
    stage_color_similarity: dict[str, Annotated[float, Field(ge=0, le=1)]] | None = Field(
        None,
        description="按细类或阶段覆盖合并阈值，如 {'hair':0.85,'background':0.8,'glasses':0.95}；"
                    "查找顺序：细类（eyes/eyebrows/glasses/hat…）→ 阶段（face/hair/decor/apparel/body/other/background）"
                    "→ 眼/眉用 pair_color_similarity，其余用 color_similarity")
    merge_gap_ratio: float = Field(
        0.02, ge=0, le=1,
        description="身体/穿戴/其它/背景：两组包围盒最近距离 <= 此比例×图对角线才允许合并；0 关闭空间约束")
    order_tolerance_ratio: float = Field(
        0.01, ge=0, le=1,
        description="就近接力时，距离在最近者 + 此比例×图对角线以内的候选里挑面积最大的")
    large_area_ratio: float = Field(
        0.05, ge=0, le=1,
        description="两组都 >= 此比例整图面积时相近色不合并（hex 全等仍合并）；0 关闭")
    impure_delta_e: float = Field(
        50, ge=0, description="区块内部最大 ΔE 达到此值（且主色占比够低）视为不纯，不参与相近色合并；0 关闭")
    impure_dominant_ratio: float = Field(
        0.34, ge=0, le=1, description="主色邻域像素占比上限，与 impure_delta_e 同时满足才标不纯")
    use_section_color: bool = Field(
        False, description="true：用 section 传入的 delegate_color 判断合并，没传或格式不对的仍自己取色；false：全部自己取色。"
                           "是否不纯始终按图片像素判断")
    decor_prompts: list[str] | None = Field(None, description="覆盖默认装饰 prompt，具体词放前面")
    apparel_prompts: list[str] | None = Field(None, description="覆盖默认穿戴 prompt，具体词放前面")
    background_prompts: list[str] | None = Field(None, description="覆盖默认背景 prompt，如 ['sky','wall','floor','background']")
    body_band_ratio: float = Field(
        0.12, ge=0, le=1,
        description="身体阶段水平条带高度 = 身体阶段纵向范围 × 此值；组按顶边落入条带，条带从上往下、条带内就近接力；0 关闭条带")
    sweep_sectors: int = Field(
        8, ge=0, le=72,
        description="other/background 绕人物中心切成几个扇区，按扇区顺序推进，同扇区涂完再走下一个；0 关闭，退回整阶段就近接力")
    sweep_clockwise: bool = Field(True, description="扇区推进方向，True 顺时针（屏幕坐标）")
    sweep_joint: bool = Field(
        False,
        description="False：other 先转完一圈，background 再转一圈；True：每个扇区内先 other 再 background，一圈转完两者")
    max_sections_per_group: int | None = Field(
        None, ge=1,
        description="每组 section 数上限，所有阶段统一；相近色合并不会超过它，hex 全等的超出时按空间就近拆成几组（同色，各自参与排序）；不传不限制")
    detect_contour_size: float | None = Field(
        None, ge=0,
        description="小区块面积门槛（像素），面积 <= 此值的 section 算小区块；> 0 时启用："
                    "全是小区块的组并入别的组（同阶段相邻 → 同阶段 → 全部相邻 → 全部，取颜色最接近）；"
                    f"有色组 >= {EDGE_MIN_GROUPS} 时，含小区块的组不进前/后 {EDGE_NO_SMALL} 个且不连续 {MAX_SMALL_RUN + 1} 个，"
                    f"前/后 {EDGE_SPAN} 个组 section 数超过 {EDGE_MAX_SECTIONS} 时按空间拆开；不传/null/0 关闭")
    debug: bool = Field(
        False,
        description="False：section 原样返回，组只有 id/delegate_color/section_list；"
                    "True：section 附带取色/归类字段，组附带 prompt/label/color_similarity，并在 masks 里返回各 prompt 的分割路径")
    mask_simplify: float = Field(1.0, ge=0, description="debug 用：masks 路径 approxPolyDP epsilon 像素，0 不简化")
    mask_min_area: float = Field(16, ge=0, description="debug 用：masks 丢弃面积小于此值的轮廓")


class SemanticOrderMask(BaseModel):
    prompt: str
    score: float
    box: list[float]
    path: str


class SemanticOrderGroupOut(BaseModel):
    prompt: str | None = None
    label: str | None = None
    color_similarity: float | None = None
    id: int | str | None = None
    delegate_color: str = ""
    section_list: list[dict]


class SemanticOrderResponse(BaseModel):
    width: int
    height: int
    elapsed_ms: int
    results: list[SemanticOrderGroupOut]
    masks: list[SemanticOrderMask] | None = None


@dataclass
class _Sec:
    item: dict
    color: str
    area: int
    impure: bool
    box: np.ndarray
    xy: tuple[float, float] | None
    crop: tuple[int, int, np.ndarray] | None
    # 请求里传入的原样 section，非 debug 时返回它
    raw: dict = field(default_factory=dict)


@dataclass
class _Group:
    stage: str
    label: str
    color: str
    members: list[_Sec] = field(default_factory=list)
    sector: int = -1

    @property
    def area(self) -> int:
        return sum(s.area for s in self.members)


def _decode_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")


def _parse_label_pos(label_pos: str) -> tuple[tuple[float, float] | None, float]:
    parts = str(label_pos or "").split()
    try:
        x, y = float(parts[0]), float(parts[1])
    except (IndexError, ValueError):
        return None, 0.0
    try:
        r = float(parts[2]) if len(parts) > 2 else 0.0
    except ValueError:
        r = 0.0
    return (x, y), max(r, 0.0)


def _prepare_section(image: np.ndarray, section: SemanticOrderSection,
                     impure_delta_e: float, impure_dominant_ratio: float,
                     use_section_color: bool = False) -> _Sec:
    item = section.model_dump()
    given_color = str(item.get("delegate_color") or "") if use_section_color else ""
    height, width = image.shape[:2]
    xy, r = _parse_label_pos(section.label_pos)
    raster = rasterize_path(section.path or "", width, height)
    crop = None
    # 面积与 cvat contour_size 同口径（几何面积），栅格 mask 只用于取色/覆盖率/包围盒
    area = path_area(section.path or "")
    color = ""
    dominant_ratio, peak_delta_e = 1.0, 0.0
    box = None
    if raster:
        x0, y0, mask = raster
        m = mask.astype(bool)
        if m.any():
            crop = (x0, y0, m)
            ys, xs = np.nonzero(m)
            box = np.array([x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1], np.float32)
            rgb, dominant_ratio, peak_delta_e = _region_color_stats(
                image[y0:y0 + m.shape[0], x0:x0 + m.shape[1]], m, 2)
            color = _to_hex(rgb)
    if not color and xy:
        ix, iy = int(xy[0]), int(xy[1])
        if 0 <= ix < width and 0 <= iy < height:
            color = _to_hex(image[iy, ix])
    if _hex_to_lab(given_color) is not None:
        color = given_color
    if box is None:
        if xy:
            box = np.array([xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r], np.float32)
        else:
            box = np.array([0, 0, width, height], np.float32)
    impure = bool(impure_delta_e > 0
                  and peak_delta_e >= impure_delta_e
                  and dominant_ratio <= impure_dominant_ratio)
    if color:
        item["delegate_color"] = color
    item["area"] = area
    item["dominant_ratio"] = round(dominant_ratio, 3)
    item["peak_delta_e"] = round(peak_delta_e, 1)
    item["color_impure"] = impure
    return _Sec(item=item, color=color, area=area, impure=impure, box=box, xy=xy, crop=crop,
                raw=section.model_dump(exclude_unset=True))


def _coverage(sec: _Sec, mask: np.ndarray) -> float:
    if sec.crop:
        x0, y0, m = sec.crop
        sub = mask[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        return float(sub[m].mean())
    if sec.xy:
        h, w = mask.shape
        ix, iy = int(sec.xy[0]), int(sec.xy[1])
        return 1.0 if 0 <= ix < w and 0 <= iy < h and mask[iy, ix] else 0.0
    return 0.0


def _assign_tiers(stage_prompts: dict[str, list[str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """按归类优先级展开成 (stage, prompt) 列表：(五官/耳朵 + 装饰, 其余按顺序)。"""
    face = stage_prompts["face"]
    specific = [("face", p) for p in face if p != FACE_SKIN_PROMPT]
    specific += [("decor", p) for p in stage_prompts["decor"]]
    tiers = [("face", p) for p in face if p == FACE_SKIN_PROMPT]
    for stage in ASSIGN_ORDER:
        if stage not in ("face", "decor"):
            tiers += [(stage, p) for p in stage_prompts[stage]]
    return specific, tiers


def _assign(sec: _Sec, unions: dict[str, np.ndarray], mask_areas: dict[str, int],
            specific: list[tuple[str, str]], tiers: list[tuple[str, str]],
            coverage_ratio: float, nested_ratio: float) -> tuple[str, str, float]:
    """返回 (stage, 细类 prompt, 覆盖率)；都不命中归 other。

    五官/装饰档：有 prompt 达到 coverage_ratio 时，覆盖率 >= min(coverage_ratio, nested_ratio) 的候选里取 mask 最小的，
    镜片里的眼睛同时被 eyes/glasses 覆盖时归眼睛，镜框只被 glasses 覆盖归眼镜。
    """
    covs = [(stage, prompt, _coverage(sec, unions[prompt])) for stage, prompt in specific if prompt in unions]
    if any(c > 0 and c >= coverage_ratio for _, _, c in covs):
        floor = min(coverage_ratio, nested_ratio)
        cands = [x for x in covs if x[2] > 0 and x[2] >= floor]
        return min(cands, key=lambda x: mask_areas[x[1]])
    for stage, prompt in tiers:
        mask = unions.get(prompt)
        if mask is None:
            continue
        cov = _coverage(sec, mask)
        if cov > 0 and cov >= coverage_ratio:
            return stage, prompt, cov
    return "other", "other", 0.0


def _similarity_for(req: SemanticOrderRequest, stage: str, label: str) -> float:
    overrides = req.stage_color_similarity or {}
    if label in overrides:
        return overrides[label]
    if stage in overrides:
        return overrides[stage]
    return req.pair_color_similarity if label in PAIR_BUCKETS else req.color_similarity


def _bucket_of(stage: str, prompt: str) -> str:
    if stage == "face":
        return FACE_BUCKET.get(prompt, "face")
    if stage in PER_LABEL_STAGES:
        return prompt
    return stage


def _box_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两组包围盒 (N,4)/(M,4) 两两最近距离，相交或相贴为 0。"""
    dx = np.maximum(0, np.maximum(a[:, None, 0] - b[None, :, 2], b[None, :, 0] - a[:, None, 2]))
    dy = np.maximum(0, np.maximum(a[:, None, 1] - b[None, :, 3], b[None, :, 1] - a[:, None, 3]))
    return np.hypot(dx, dy).astype(np.float32)


def _group_gap_matrix(groups: list[_Group]) -> np.ndarray:
    """组与组之间：两组区块包围盒的最近距离。"""
    boxes = np.stack([s.box for g in groups for s in g.members])
    starts = np.cumsum([0] + [len(g.members) for g in groups[:-1]])
    sec_gap = _box_gap(boxes, boxes)
    return np.minimum.reduceat(np.minimum.reduceat(sec_gap, starts, axis=0), starts, axis=1)


def _connected(members: list[_Sec], gap_px: float) -> list[list[_Sec]]:
    boxes = np.stack([s.box for s in members])
    near = _box_gap(boxes, boxes) <= gap_px
    parent = list(range(len(members)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(near, 1))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    comps: dict[int, list[_Sec]] = defaultdict(list)
    for i, s in enumerate(members):
        comps[find(i)].append(s)
    return list(comps.values())


def _split_spatial(members: list[_Sec], max_n: int) -> list[list[_Sec]]:
    """超过 max_n 时均分成 ceil(n/max_n) 块：从最靠上的区块起步，每次吸收离当前块最近的区块，攒满一块再开下一块。"""
    if max_n <= 0 or len(members) <= max_n:
        return [members]
    k = math.ceil(len(members) / max_n)
    size = math.ceil(len(members) / k)
    boxes = np.stack([s.box for s in members])
    gap = _box_gap(boxes, boxes)
    remaining = set(range(len(members)))
    chunks: list[list[_Sec]] = []
    while remaining:
        seed = min(remaining, key=lambda i: (boxes[i, 1], boxes[i, 0]))
        chunk = [seed]
        remaining.discard(seed)
        dist = gap[seed].copy()
        while remaining and len(chunk) < size:
            nxt = min(remaining, key=lambda i: dist[i])
            chunk.append(nxt)
            remaining.discard(nxt)
            dist = np.minimum(dist, gap[nxt])
        chunks.append([members[i] for i in chunk])
    return chunks


def _hex_to_lab(color: str) -> np.ndarray | None:
    c = (color or "").strip().lstrip("#")
    if len(c) != 6:
        return None
    try:
        rgb = np.array([int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)], np.uint8)
    except ValueError:
        return None
    return _rgb_to_lab(rgb[None, :])[0]


def _merge_bucket(secs: list[_Sec], stage: str, label: str, *,
                  min_similarity: float, gap_px: float,
                  large_area_px: float, block_impure: bool, sector: int = -1,
                  max_sections: int = 0, impure_similarity: float = 1) -> list[_Group]:
    """hex 全等先成组（有空间约束时按相邻拆成连通块），再贪心合并相近色，保留面积大那组的颜色。

    impure_similarity < 1 时，相似度达到它的不纯区块也能合并，合并后是否不纯以面积大的那组为准。

    max_sections > 0 时每组 section 数不超过它：hex 全等的组超出就按空间拆块，相近色合并超出就不合并。
    """
    by_hex: dict[str, list[_Sec]] = defaultdict(list)
    for s in secs:
        by_hex[s.color].append(s)
    groups: list[_Group] = []
    for color, members in by_hex.items():
        comps = _connected(members, gap_px) if gap_px > 0 and len(members) > 1 else [members]
        for comp in comps:
            groups.extend(_Group(stage, label, color, chunk, sector)
                          for chunk in _split_spatial(comp, max_sections))

    n = len(groups)
    if min_similarity >= 1 or n < 2:
        return groups

    labs = np.zeros((n, 3), np.float32)
    valid = np.zeros(n, bool)
    for i, g in enumerate(groups):
        lab = _hex_to_lab(g.color)
        if lab is not None:
            labs[i] = lab
            valid[i] = True
    sim = np.maximum(0.0, 1.0 - _delta_e2000(labs[:, None, :], labs[None, :, :]) / 100.0)
    sim[~valid, :] = -np.inf
    sim[:, ~valid] = -np.inf
    np.fill_diagonal(sim, -np.inf)
    gap = _group_gap_matrix(groups) if gap_px > 0 else None
    area = np.array([g.area for g in groups], np.float64)
    impure = np.array([any(s.impure for s in g.members) for g in groups])
    count = np.array([len(g.members) for g in groups])
    alive = np.ones(n, bool)

    while True:
        ok = alive[:, None] & alive[None, :]
        if gap is not None:
            ok &= gap <= gap_px
        masked = np.where(ok, sim, -np.inf)
        i, j = divmod(int(masked.argmax()), n)
        s_ij = masked[i, j]
        if not np.isfinite(s_ij) or s_ij < min_similarity:
            break
        # 面积/数量只增不减、不纯只会传染，这几类阻断可以永久生效；数量上限对 hex 全等（拆出来的同色块）也生效
        if max_sections > 0 and count[i] + count[j] > max_sections:
            sim[i, j] = sim[j, i] = -np.inf
            continue
        if s_ij < 1 and large_area_px > 0 and area[i] >= large_area_px and area[j] >= large_area_px:
            sim[i, j] = sim[j, i] = -np.inf
            continue
        if s_ij < impure_similarity and block_impure and (impure[i] or impure[j]):
            sim[i, j] = sim[j, i] = -np.inf
            continue
        if area[j] > area[i]:
            i, j = j, i
        groups[i].members.extend(groups[j].members)
        area[i] += area[j]
        count[i] += count[j]
        if impure_similarity >= 1 or s_ij < impure_similarity:
            impure[i] |= impure[j]
        alive[j] = False
        if gap is not None:
            gap[i, :] = gap[:, i] = np.minimum(gap[i, :], gap[j, :])
            gap[i, i] = 0
    return [g for k, g in enumerate(groups) if alive[k]]


def _pick(dist: np.ndarray, remaining: list[int], tie: np.ndarray, tol_px: float) -> int:
    best = min(dist[k] for k in remaining)
    cands = [k for k in remaining if dist[k] <= best + tol_px]
    return max(cands, key=lambda k: tie[k])


def _gap_to_tail(tail: _Group, groups: list[_Group]) -> np.ndarray:
    tail_boxes = np.stack([s.box for s in tail.members])
    boxes = np.stack([s.box for g in groups for s in g.members])
    starts = np.cumsum([0] + [len(g.members) for g in groups[:-1]])
    return np.minimum.reduceat(_box_gap(tail_boxes, boxes).min(axis=0), starts)


def _order_stage(groups: list[_Group], tail: _Group | None, tol_px: float,
                 start: int | None = None, prefer_top: bool = False) -> list[_Group]:
    """就近接力：起点是 start，或离上一阶段末组最近的组（第一阶段用最大组），之后每步接离当前组最近的。

    距离在容差内的候选默认取面积最大的；prefer_top 时取顶边最靠上的。
    """
    if len(groups) <= 1:
        return list(groups)
    areas = np.array([g.area for g in groups], np.float64)
    tie = -np.array([_group_top(g) for g in groups]) if prefer_top else areas
    gap = _group_gap_matrix(groups)
    remaining = list(range(len(groups)))
    if start is not None:
        cur = start
    elif tail is None:
        cur = int(areas.argmax())
    else:
        cur = _pick(_gap_to_tail(tail, groups), remaining, tie, tol_px)
    ordered = [cur]
    remaining.remove(cur)
    while remaining:
        cur = _pick(gap[cur], remaining, tie, tol_px)
        ordered.append(cur)
        remaining.remove(cur)
    return [groups[k] for k in ordered]


def _group_top(g: _Group) -> float:
    return float(min(s.box[1] for s in g.members))


def _split_head_decor(decor: list[_Group], face: list[_Group]) -> tuple[list[_Group], list[_Group]]:
    """顶边高于脸部最下沿的装饰算头部（帽子、眼镜、耳环），其余（项链等）跟身体一起排。"""
    if face:
        face_bottom = max(float(s.box[3]) for g in face for s in g.members)
        is_head = [_group_top(g) < face_bottom for g in decor]
    else:
        is_head = [g.label in HEAD_DECOR_LABELS for g in decor]
    return ([g for g, h in zip(decor, is_head) if h],
            [g for g, h in zip(decor, is_head) if not h])


def _split_animal_decor(decor: list[_Group], face: list[_Group],
                        hair: list[_Group]) -> tuple[list[_Group], list[_Group]]:
    """动物装饰的词不固定，只按位置分：面积加权中心高于头部最下沿的算头部装饰，其余跟身体一起排。没识别到头时全部跟身体排。"""
    head = face + hair
    if not head:
        return [], list(decor)
    head_bottom = max(float(s.box[3]) for g in head for s in g.members)
    is_head = [_subject_center(g.members, 0, 0)[1] < head_bottom for g in decor]
    return ([g for g, h in zip(decor, is_head) if h],
            [g for g, h in zip(decor, is_head) if not h])


def _order_bands(groups: list[_Group], tail: _Group | None, tol_px: float, band_ratio: float) -> list[_Group]:
    """按组顶边切成水平条带，条带从上往下；条带内从最靠上的组起步（并列时取离 tail 最近的），再就近接力。"""
    if not groups:
        return []
    tops = np.array([_group_top(g) for g in groups])
    bottom = max(float(s.box[3]) for g in groups for s in g.members)
    band_px = (bottom - tops.min()) * band_ratio
    if band_px <= 0:
        return _order_stage(groups, tail, tol_px)
    band_of = ((tops - tops.min()) // band_px).astype(int)
    out: list[_Group] = []
    for band in sorted(set(band_of.tolist())):
        members = [g for g, b in zip(groups, band_of) if b == band]
        member_tops = np.array([_group_top(g) for g in members])
        topmost = [k for k in range(len(members)) if member_tops[k] <= member_tops.min() + tol_px]
        if tail is not None and len(topmost) > 1:
            to_tail = _gap_to_tail(tail, members)
            start = min(topmost, key=lambda k: to_tail[k])
        else:
            start = topmost[0]
        ordered = _order_stage(members, tail, tol_px, start=start, prefer_top=True)
        out.extend(ordered)
        if ordered:
            tail = ordered[-1]
    return out


def _sec_center(sec: _Sec) -> tuple[float, float]:
    if sec.xy:
        return sec.xy
    b = sec.box
    return float(b[0] + b[2]) / 2, float(b[1] + b[3]) / 2


def _subject_center(secs: list[_Sec], width: int, height: int) -> tuple[float, float]:
    """人物各阶段区块按面积加权的中心；没有人物退回图片中心。"""
    if not secs:
        return width / 2, height / 2
    pts = np.array([_sec_center(s) for s in secs], np.float64)
    w = np.array([max(s.area, 1) for s in secs], np.float64)
    c = (pts * w[:, None]).sum(axis=0) / w.sum()
    return float(c[0]), float(c[1])


def _sector_of(sec: _Sec, center: tuple[float, float], n: int) -> int:
    # 屏幕坐标 y 向下，atan2 角度增大即视觉上的顺时针
    x, y = _sec_center(sec)
    angle = math.atan2(y - center[1], x - center[0]) % (2 * math.pi)
    return int(angle / (2 * math.pi / n)) % n


def _order_sweep(stage_groups: list[list[_Group]], tail: _Group | None, tol_px: float,
                 n_sectors: int, clockwise: bool) -> list[_Group]:
    """从离 tail 最近那组所在扇区开始，按方向逐个扇区推进；扇区内依 stage_groups 的阶段顺序就近接力。"""
    everything = [g for groups in stage_groups for g in groups]
    if not everything:
        return []
    if tail is None:
        start = max(everything, key=lambda g: g.area).sector
    else:
        start = everything[int(_gap_to_tail(tail, everything).argmin())].sector
    step = 1 if clockwise else -1
    out: list[_Group] = []
    for k in range(n_sectors):
        sector = (start + step * k) % n_sectors
        for groups in stage_groups:
            ordered = _order_stage([g for g in groups if g.sector == sector], tail, tol_px)
            out.extend(ordered)
            if ordered:
                tail = ordered[-1]
    return out


def _absorb_small_groups(by_stage: dict[str, list[_Group]], is_small: Callable[[_Sec], bool],
                         gap_px: float, max_sections: int) -> None:
    """全是小区块的组并入别的组：同阶段相邻 → 同阶段 → 全部阶段相邻 → 全部阶段，各档取颜色最接近；目标沿用自己的颜色。"""
    groups = [g for gs in by_stage.values() for g in gs]
    victims = sorted((g for g in groups if g.members and all(is_small(s) for s in g.members)),
                     key=lambda g: g.area)
    victim_ids = {id(g) for g in victims}
    for g in victims:
        targets = [t for t in groups if id(t) not in victim_ids
                   and (max_sections <= 0 or len(t.members) + len(g.members) <= max_sections)]
        if not targets:
            continue
        lab = _hex_to_lab(g.color)
        labs = [_hex_to_lab(t.color) for t in targets]
        de = np.array([float(_delta_e2000(lab, t_lab)) if lab is not None and t_lab is not None else np.inf
                       for t_lab in labs])
        near = _gap_to_tail(g, targets) <= gap_px
        same = np.array([t.stage == g.stage for t in targets])
        for allowed in (same & near, same, near, np.ones(len(targets), bool)):
            if allowed.any():
                target = targets[int(np.where(allowed, de, np.inf).argmin())] if np.isfinite(de[allowed]).any() \
                    else targets[int(np.flatnonzero(allowed)[0])]
                break
        target.members.extend(g.members)
        by_stage[g.stage].remove(g)
        groups.remove(g)


def _split_keep_large(members: list[_Sec], max_n: int, is_small: Callable[[_Sec], bool]) -> list[list[_Sec]]:
    """按空间拆成每块 <= max_n，并让每块至少有一个非小区块（全是小区块的组过不了提交校验）。"""
    if len(members) <= max_n:
        return [members]
    k = math.ceil(len(members) / max_n)
    large = [s for s in members if not is_small(s)]
    small = [s for s in members if is_small(s)]
    if len(large) < k:
        return _split_spatial(members, max_n)
    chunks = _split_spatial(large, math.ceil(len(large) / k))
    if len(chunks) < k:
        return _split_spatial(members, max_n)
    for s in small:
        room = [i for i, c in enumerate(chunks) if len(c) < max_n]
        if not room:
            return _split_spatial(members, max_n)
        gaps = [float(_box_gap(s.box[None], np.stack([m.box for m in chunks[i]])).min()) for i in room]
        chunks[room[int(np.argmin(gaps))]].append(s)
    return chunks


def _split_edges(ordered: list[_Group], is_small: Callable[[_Sec], bool]) -> bool:
    """前/后 EDGE_SPAN 个位置上 section 数超过 EDGE_MAX_SECTIONS 的组，原地按空间拆开（同色，连续排）。"""
    changed = False
    i = 0
    while i < len(ordered):
        pos, n = i + 1, len(ordered)
        g = ordered[i]
        in_edge = pos <= EDGE_SPAN or pos >= max(n - EDGE_SPAN + 1, EDGE_SPAN + 1)
        if in_edge and len(g.members) > EDGE_MAX_SECTIONS:
            chunks = _split_keep_large(g.members, EDGE_MAX_SECTIONS, is_small)
            ordered[i:i + 1] = [_Group(g.stage, g.label, g.color, c, g.sector) for c in chunks]
            changed = True
        i += 1
    return changed


def _place_small_groups(ordered: list[_Group], is_small: Callable[[_Sec], bool]) -> bool:
    """含小区块的组挪出前/后 EDGE_NO_SMALL 个位置，并打断连续超过 MAX_SMALL_RUN 个的情况；其余尽量保持原顺序。

    前 EDGE_NO_SMALL 个放最靠前的非小组，末尾留最靠后的 EDGE_NO_SMALL 个非小组，中间按原顺序，
    连续小组到上限时从后面提一个非小组插进来；剩下的非小组只够隔开剩下的小组时，先放小组把非小组留着；
    非小组不够时尽力而为。
    """

    def need_large(small_left: int) -> int:
        return max(0, math.ceil((small_left - MAX_SMALL_RUN) / MAX_SMALL_RUN))

    n = len(ordered)
    flags = [any(is_small(s) for s in g.members) for g in ordered]
    large_idx = [i for i in range(n) if not flags[i]]
    head = large_idx[:EDGE_NO_SMALL]
    tail = large_idx[EDGE_NO_SMALL:][-EDGE_NO_SMALL:]
    used = set(head) | set(tail)
    pending = [i for i in range(n) if i not in used]
    out = list(head)
    run = 0
    small_left = sum(flags[i] for i in pending)
    large_left = len(pending) - small_left
    while pending:
        i = pending[0]
        if flags[i] and run >= MAX_SMALL_RUN:
            i = next((k for k in pending if not flags[k]), i)
        elif not flags[i] and small_left and run < MAX_SMALL_RUN and large_left - 1 < need_large(small_left):
            i = next(k for k in pending if flags[k])
        pending.remove(i)
        small_left -= flags[i]
        large_left -= not flags[i]
        out.append(i)
        run = run + 1 if flags[i] else 0
    out += tail
    if out == list(range(n)):
        return False
    ordered[:] = [ordered[i] for i in out]
    return True


def _apply_edge_rules(ordered: list[_Group], is_small: Callable[[_Sec], bool], max_rounds: int = 5) -> None:
    """拆分会让位置后移、挪位会把大组提到前面，两步交替到稳定。"""
    for _ in range(max_rounds):
        changed = _split_edges(ordered, is_small)
        changed = _place_small_groups(ordered, is_small) or changed
        if not changed:
            break


def build_router(get_model: Callable[[], object]) -> APIRouter:
    router = APIRouter()

    # exclude_unset：非 debug 时不显式赋值的 prompt/label/color_similarity/masks 不出现在响应里
    @router.post("/segment_semantic_order", response_model=SemanticOrderResponse, response_model_exclude_unset=True)
    def segment_semantic_order(req: SemanticOrderRequest):
        image = _decode_image(req.image)
        start = time.time()
        image_np = np.asarray(image)
        width, height = image.width, image.height
        diag = math.hypot(width, height)

        animal = req.subject == "animal"
        stage_prompts = dict(ANIMAL_STAGE_PROMPTS if animal else DEFAULT_STAGE_PROMPTS)
        if req.decor_prompts:
            stage_prompts["decor"] = [p.strip() for p in req.decor_prompts if p.strip()]
        if req.apparel_prompts:
            stage_prompts["apparel"] = [p.strip() for p in req.apparel_prompts if p.strip()]
        if req.background_prompts:
            stage_prompts["background"] = [p.strip() for p in req.background_prompts if p.strip()]
        specific, tiers = _assign_tiers(stage_prompts)
        prompts = list(dict.fromkeys(p for _, p in specific + tiers))

        unions: dict[str, np.ndarray] = {}
        masks_out: list[SemanticOrderMask] | None = [] if req.debug else None
        for prompt, score, box, mask in get_model().segment(
                image, prompts, req.threshold, req.mask_threshold):
            m = mask > 0
            unions[prompt] = unions[prompt] | m if prompt in unions else m
            if masks_out is not None:
                path = mask_to_svg_path(mask, simplify=req.mask_simplify, min_area=req.mask_min_area)
                if path:
                    masks_out.append(SemanticOrderMask(
                        prompt=prompt, score=round(score, 4), box=[round(v, 1) for v in box], path=path))
        mask_areas = {p: int(m.sum()) for p, m in unions.items()}

        assigned: list[tuple[_Sec, str, str]] = []
        for group in req.group_list:
            for section in group.section_list:
                sec = _prepare_section(image_np, section, req.impure_delta_e, req.impure_dominant_ratio,
                                       req.use_section_color)
                stage, prompt, cov = _assign(sec, unions, mask_areas, specific, tiers,
                                             req.coverage_ratio, req.nested_coverage_ratio)
                if animal and stage == "other":
                    stage, prompt = "body", "body"
                sec.item["stage"] = stage
                sec.item["semantic"] = prompt
                sec.item["coverage"] = round(cov, 3)
                assigned.append((sec, stage, prompt))
        n_sections = len(assigned)

        sweep = req.sweep_sectors > 0
        center = _subject_center([s for s, st, _ in assigned if st in PERSON_STAGES], width, height)
        # 扇区进桶：other/background 不跨扇区合并，保证按扇区推进时同一组不会横跨两边
        buckets: dict[tuple[str, str, int], list[_Sec]] = defaultdict(list)
        for sec, stage, prompt in assigned:
            sector = _sector_of(sec, center, req.sweep_sectors) if sweep and stage in SWEEP_STAGES else -1
            if sector >= 0:
                sec.item["sector"] = sector
            label = "ear" if animal and prompt == "ear" else _bucket_of(stage, prompt)
            buckets[(stage, label, sector)].append(sec)

        large_area_px = width * height * req.large_area_ratio
        by_stage: dict[str, list[_Group]] = defaultdict(list)
        for (stage, label, sector), secs in buckets.items():
            pair = label in PAIR_BUCKETS
            by_stage[stage].extend(_merge_bucket(
                secs, stage, label,
                min_similarity=_similarity_for(req, stage, label),
                gap_px=req.merge_gap_ratio * diag * ANIMAL_DECOR_GAP_SCALE if animal and stage == "decor"
                else req.merge_gap_ratio * diag if stage in SPATIAL_MERGE_STAGES else 0,
                large_area_px=large_area_px,
                block_impure=not pair,
                sector=sector,
                max_sections=req.max_sections_per_group or 0,
                impure_similarity=ANIMAL_IMPURE_SIMILARITY if animal else 1))

        small_px = req.detect_contour_size or 0

        def is_small(s: _Sec) -> bool:
            return 0 < s.area <= small_px

        if small_px > 0:
            for sec, _, _ in assigned:
                sec.item["small"] = is_small(sec)
            _absorb_small_groups(by_stage, is_small, req.merge_gap_ratio * diag, req.max_sections_per_group or 0)

        tail = None
        tol_px = req.order_tolerance_ratio * diag
        ordered_all: list[_Group] = []
        if animal:
            head_decor, body_decor = _split_animal_decor(by_stage["decor"], by_stage["face"], by_stage["hair"])
            head_stages = ([g for g in by_stage["face"] if g.label != "ear"],
                           [g for g in by_stage["face"] if g.label == "ear"], by_stage["hair"], head_decor)
        else:
            head_decor, body_decor = _split_head_decor(by_stage["decor"], by_stage["face"])
            face_decor = [g for g in head_decor if g.label in FACE_DECOR_LABELS]
            hair_decor = [g for g in head_decor if g.label not in FACE_DECOR_LABELS]
            head_stages = (by_stage["face"], face_decor, by_stage["hair"], hair_decor)
        for groups in head_stages:
            ordered = _order_stage(groups, tail, tol_px)
            ordered_all.extend(ordered)
            if ordered:
                tail = ordered[-1]
        ordered = _order_bands(by_stage["body"] + body_decor + by_stage["apparel"],
                               tail, tol_px, req.body_band_ratio)
        ordered_all.extend(ordered)
        if ordered:
            tail = ordered[-1]
        if not sweep:
            for stage in SWEEP_STAGES:
                ordered = _order_stage(by_stage[stage], tail, tol_px)
                ordered_all.extend(ordered)
                if ordered:
                    tail = ordered[-1]
        else:
            passes = ([[by_stage[s] for s in SWEEP_STAGES]] if req.sweep_joint
                      else [[by_stage[s]] for s in SWEEP_STAGES])
            for stage_groups in passes:
                ordered = _order_sweep(stage_groups, tail, tol_px, req.sweep_sectors, req.sweep_clockwise)
                ordered_all.extend(ordered)
                if ordered:
                    tail = ordered[-1]

        if small_px > 0 and len(ordered_all) >= EDGE_MIN_GROUPS:
            _apply_edge_rules(ordered_all, is_small)

        results = [SemanticOrderGroupOut(id=req.group_list[0].id, delegate_color="", section_list=[])]
        for g in ordered_all:
            g.members.sort(key=lambda s: s.area, reverse=True)
            if req.debug:
                results.append(SemanticOrderGroupOut(
                    prompt=g.stage, label=g.label, color_similarity=_similarity_for(req, g.stage, g.label),
                    id=None, delegate_color=g.color,
                    section_list=[s.item for s in g.members]))
            else:
                results.append(SemanticOrderGroupOut(
                    id=None, delegate_color=g.color, section_list=[s.raw for s in g.members]))

        elapsed_ms = int((time.time() - start) * 1000)
        logger.info("segment_semantic_order %dx%d sections=%d groups=%d %dms",
                    width, height, n_sections, len(results), elapsed_ms)
        if req.debug:
            return SemanticOrderResponse(width=width, height=height, elapsed_ms=elapsed_ms, results=results,
                                         masks=masks_out)
        return SemanticOrderResponse(width=width, height=height, elapsed_ms=elapsed_ms, results=results)

    return router
