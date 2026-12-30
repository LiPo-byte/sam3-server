"""小色块提交规则，移植自 sam3/app/semantic_order.py 的同名函数；首尾拆分时非小色块不够分，
多出的小色块并到别的组，不再拆出全是小色块的组。

位置从 1 起，不含首个空组：
- 全是小色块的组并入别的组
- 组数 >= EDGE_MIN_GROUPS 时：前/后 EDGE_SPAN 个组每组不超过 EDGE_MAX_SECTIONS 个 section；
  含小色块的组不进前/后 EDGE_NO_SMALL 个，且不连续超过 MAX_SMALL_RUN 个

小色块以 cvat 的判定为准：配置 detect_smaller_regions 里的 path（contour_size 与 cvat 同口径），按 path 匹配 section。
组是 {"delegate_color", "section_list"}；boxes / entry_of 以 id(section) 为键。
"""
import math
from typing import Callable

import numpy as np

from .color import _delta_e2000, _rgb_to_lab

EDGE_MIN_GROUPS = 12
EDGE_NO_SMALL = 5
MAX_SMALL_RUN = 2
EDGE_SPAN = 10
EDGE_MAX_SECTIONS = 10
# 包围盒最近距离 <= 此比例×图对角线算相邻（semantic_order merge_gap_ratio 的默认值）
ADJACENT_GAP_RATIO = 0.02

IsSmall = Callable[[dict], bool]


def normalize_path(path) -> str:
    return " ".join(str(path or "").split())


def small_paths(config: dict) -> set[str]:
    """配置 detect_smaller_regions 里的 path（空白归一化）；没有这个字段返回空集。"""
    regions = config.get("detect_smaller_regions")
    if not isinstance(regions, list):
        return set()
    return {normalize_path(r.get("path")) for r in regions if isinstance(r, dict) and r.get("path")}


def _lab(color: str | None) -> np.ndarray | None:
    c = (color or "").strip().lstrip("#")
    if len(c) != 6:
        return None
    try:
        rgb = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return None
    return _rgb_to_lab([rgb])[0]


def _box_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两组包围盒 (N,4)/(M,4) 两两最近距离，相交或相贴为 0。"""
    dx = np.maximum(0, np.maximum(a[:, None, 0] - b[None, :, 2], b[None, :, 0] - a[:, None, 2]))
    dy = np.maximum(0, np.maximum(a[:, None, 1] - b[None, :, 3], b[None, :, 1] - a[:, None, 3]))
    return np.hypot(dx, dy).astype(np.float32)


def _stack(sections: list[dict], boxes: dict[int, np.ndarray]) -> np.ndarray:
    return np.stack([boxes[id(s)] for s in sections])


def _closest_target(color: str | None, sections: list[dict], targets: list[dict],
                    boxes: dict[int, np.ndarray], entry_of: dict[int, str], gap_px: float) -> dict:
    """同 entry 相邻 → 同 entry → 任意相邻 → 任意，各档取颜色最接近；targets 不能为空。"""
    lab = _lab(color)
    labs = [_lab(t.get("delegate_color")) for t in targets]
    de = np.array([float(_delta_e2000(lab, t_lab)) if lab is not None and t_lab is not None else np.inf
                   for t_lab in labs])
    src = _stack(sections, boxes)
    near = np.array([float(_box_gap(src, _stack(t["section_list"], boxes)).min()) <= gap_px for t in targets])
    entries = {entry_of.get(id(s)) for s in sections}
    same = np.array([bool(entries & {entry_of.get(id(s)) for s in t["section_list"]}) for t in targets])
    for allowed in (same & near, same, near):
        if allowed.any():
            break
    else:
        allowed = np.ones(len(targets), bool)
    if np.isfinite(de[allowed]).any():
        return targets[int(np.where(allowed, de, np.inf).argmin())]
    return targets[int(np.flatnonzero(allowed)[0])]


def _absorb_small_groups(groups: list[dict], is_small: IsSmall, boxes: dict[int, np.ndarray],
                         entry_of: dict[int, str], gap_px: float, max_sections: int = 0) -> None:
    """全是小色块的组并入别的组（见 _closest_target），目标沿用自己的颜色和位置。

    max_sections > 0 时只并进装得下的组；没有组装得下整组时逐个并，所有组都满了才允许超出。
    """
    victims = sorted((g for g in groups if g["section_list"] and all(is_small(s) for s in g["section_list"])),
                     key=lambda g: sum(s.get("area") or 0 for s in g["section_list"]))
    victim_ids = {id(g) for g in victims}
    for g in victims:
        targets = [t for t in groups if id(t) not in victim_ids]
        if not targets:
            continue
        whole = [t for t in targets
                 if max_sections <= 0 or len(t["section_list"]) + len(g["section_list"]) <= max_sections]
        for secs in [g["section_list"]] if whole else [[s] for s in g["section_list"]]:
            room = whole or [t for t in targets if len(t["section_list"]) < max_sections] or targets
            target = _closest_target(g.get("delegate_color"), secs, room, boxes, entry_of, gap_px)
            target["section_list"].extend(secs)
        # dict 的 remove 按值比较，同色同内容的两组会删错，按身份删
        del groups[next(i for i, x in enumerate(groups) if x is g)]


def _split_spatial(members: list[dict], max_n: int, boxes: dict[int, np.ndarray]) -> list[list[dict]]:
    """超过 max_n 时均分成 ceil(n/max_n) 块：从最靠上的区块起步，每次吸收离当前块最近的区块，攒满一块再开下一块。"""
    if max_n <= 0 or len(members) <= max_n:
        return [members]
    k = math.ceil(len(members) / max_n)
    size = math.ceil(len(members) / k)
    box = _stack(members, boxes)
    gap = _box_gap(box, box)
    remaining = set(range(len(members)))
    chunks: list[list[dict]] = []
    while remaining:
        seed = min(remaining, key=lambda i: (box[i, 1], box[i, 0]))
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


def _split_keep_large(members: list[dict], max_n: int, is_small: IsSmall,
                      boxes: dict[int, np.ndarray]) -> tuple[list[list[dict]], list[dict]]:
    """按空间拆成每块 <= max_n，并让每块至少有一个非小色块。

    返回 (chunks, overflow)：非小色块不够分时，装不下的小色块放进 overflow，由调用方并到别的组。
    """
    if len(members) <= max_n:
        return [members], []
    k = math.ceil(len(members) / max_n)
    large = [s for s in members if not is_small(s)]
    small = [s for s in members if is_small(s)]
    if not large:
        return [], small
    chunks = _split_spatial(large, math.ceil(len(large) / k), boxes)
    if len(chunks) < k <= len(large):
        chunks = _split_spatial(large, len(large) // k, boxes)
    overflow: list[dict] = []
    for s in small:
        room = [i for i, c in enumerate(chunks) if len(c) < max_n]
        if not room:
            overflow.append(s)
            continue
        gaps = [float(_box_gap(boxes[id(s)][None], _stack(chunks[i], boxes)).min()) for i in room]
        chunks[room[int(np.argmin(gaps))]].append(s)
    return chunks, overflow


def _in_edge(pos: int, n: int) -> bool:
    return pos <= EDGE_SPAN or pos >= max(n - EDGE_SPAN + 1, EDGE_SPAN + 1)


def _spill_small(secs: list[dict], src: dict, ordered: list[dict], skip_ids: set[int], is_small: IsSmall,
                 boxes: dict[int, np.ndarray], entry_of: dict[int, str], gap_px: float,
                 max_sections: int = 0) -> list[dict]:
    """小色块逐个并到别的组（见 _closest_target），返回没地方放的。

    目标不在前/后 EDGE_NO_SMALL 个位置、不是全小色块组，在首尾 EDGE_SPAN 内的不超 EDGE_MAX_SECTIONS，
    max_sections > 0 时其余的不超 max_sections。
    """
    n = len(ordered)
    left: list[dict] = []
    for s in secs:
        cands = []
        for i, t in enumerate(ordered):
            pos = i + 1
            if id(t) in skip_ids or pos <= EDGE_NO_SMALL or pos > n - EDGE_NO_SMALL \
                    or all(is_small(m) for m in t["section_list"]):
                continue
            if max_sections > 0 and len(t["section_list"]) >= max_sections:
                continue
            if not _in_edge(pos, n) or len(t["section_list"]) < EDGE_MAX_SECTIONS:
                cands.append(t)
        if not cands:
            left.append(s)
            continue
        color = s.get("delegate_color") or src.get("delegate_color")
        _closest_target(color, [s], cands, boxes, entry_of, gap_px)["section_list"].append(s)
    return left


def _split_edge_group(ordered: list[dict], i: int, slots: int, at_tail: bool, is_small: IsSmall,
                      boxes: dict[int, np.ndarray], entry_of: dict[int, str], gap_px: float,
                      max_sections: int = 0) -> int:
    """原地拆开 ordered[i]（同色，连续排），返回拆成几组。slots 是从它起（at_tail 时到它为止）还受限的位置数。

    只切出填满 slots 个位置的块，其余 section（含全部小色块）合成一组留在受限范围外，at_tail 时排在块前面。
    整组拆完也填不满 slots 时全部拆开；非小色块不够分时，多出的小色块并到别的组（见 _spill_small），
    实在没地方放才单独成块。
    """
    g = ordered[i]
    secs = g["section_list"]
    large = [s for s in secs if not is_small(s)]
    chunks = _split_spatial(large, EDGE_MAX_SECTIONS, boxes) if large else []
    if len(chunks) > slots:
        edge = chunks[-slots:] if at_tail else chunks[:slots]
        edge_ids = {id(s) for c in edge for s in c}
        rest = [s for s in secs if id(s) not in edge_ids]
        parts = [{**g, "section_list": c} for c in ([rest, *edge] if at_tail else [*edge, rest])]
        ordered[i:i + 1] = parts
        return len(parts)
    chunks, overflow = _split_keep_large(secs, EDGE_MAX_SECTIONS, is_small, boxes)
    parts = [{**g, "section_list": c} for c in chunks]
    ordered[i:i + 1] = parts
    left = _spill_small(overflow, g, ordered, {id(p) for p in parts}, is_small, boxes, entry_of, gap_px,
                        max_sections)
    extra = [{**g, "section_list": c}
             for c in (_split_spatial(left, EDGE_MAX_SECTIONS, boxes) if left else [])]
    ordered[i + len(parts):i + len(parts)] = extra
    return len(parts) + len(extra)


def _split_edges(ordered: list[dict], is_small: IsSmall, boxes: dict[int, np.ndarray],
                 entry_of: dict[int, str], gap_px: float, max_sections: int = 0) -> bool:
    """前/后 EDGE_SPAN 个位置上 section 数超过 EDGE_MAX_SECTIONS 的组，只拆受限的位置（见 _split_edge_group）。

    前段从前往后、后段从后往前，拆分让组数变多时剩余的受限位置数仍然准确。
    """
    changed = False
    i = 0
    while i < min(EDGE_SPAN, len(ordered)):
        if len(ordered[i]["section_list"]) > EDGE_MAX_SECTIONS:
            i += _split_edge_group(ordered, i, EDGE_SPAN - i, False, is_small, boxes, entry_of, gap_px, max_sections)
            changed = True
        else:
            i += 1
    after = 0
    while after < EDGE_SPAN and len(ordered) - 1 - after >= EDGE_SPAN:
        i = len(ordered) - 1 - after
        if len(ordered[i]["section_list"]) > EDGE_MAX_SECTIONS:
            after += _split_edge_group(ordered, i, EDGE_SPAN - after, True, is_small, boxes, entry_of, gap_px,
                                       max_sections)
            changed = True
        else:
            after += 1
    return changed


def _place_small_groups(ordered: list[dict], is_small: IsSmall) -> bool:
    """含小色块的组挪出前/后 EDGE_NO_SMALL 个位置，并打断连续超过 MAX_SMALL_RUN 个的情况；其余尽量保持原顺序。

    前 EDGE_NO_SMALL 个放最靠前的非小组，末尾留最靠后的 EDGE_NO_SMALL 个非小组，中间按原顺序，
    连续小组到上限时从后面提一个非小组插进来；剩下的非小组只够隔开剩下的小组时，先放小组把非小组留着；
    非小组不够时尽力而为。
    """

    def need_large(small_left: int) -> int:
        return max(0, math.ceil((small_left - MAX_SMALL_RUN) / MAX_SMALL_RUN))

    n = len(ordered)
    flags = [any(is_small(s) for s in g["section_list"]) for g in ordered]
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


def apply_small_region_rules(ordered: list[dict], is_small: IsSmall, boxes: dict[int, np.ndarray],
                             entry_of: dict[int, str], gap_px: float, max_rounds: int = 5,
                             max_sections: int = 0) -> None:
    """ordered 是排好序的组（不含首个空组），原地修改。拆分会让位置后移、挪位会把大组提到前面，两步交替到稳定。"""
    _absorb_small_groups(ordered, is_small, boxes, entry_of, gap_px, max_sections)
    if len(ordered) < EDGE_MIN_GROUPS:
        return
    for _ in range(max_rounds):
        changed = _split_edges(ordered, is_small, boxes, entry_of, gap_px, max_sections)
        changed = _place_small_groups(ordered, is_small) or changed
        if not changed:
            break
