"""Per-path depth coefficients from a depth map."""
import cv2
import numpy as np

from .svg_raster import rasterize_path


def normalize_depth(depth: np.ndarray, low_pct: float = 2, high_pct: float = 98) -> np.ndarray:
    """Map to 0-1 (1 = nearest) by percentiles, so a few extreme pixels don't squash the scale."""
    low, high = np.percentile(depth, [low_pct, high_pct])
    if high <= low:
        return np.zeros(depth.shape, np.float32)
    return np.clip((depth - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _label_xy(label_pos: str) -> tuple[int, int] | None:
    try:
        x, y = (float(v) for v in str(label_pos or "").split()[:2])
    except ValueError:
        return None
    return int(x), int(y)


def section_depth(depth: np.ndarray, path: str, label_pos: str, inset: int = 2, radius: int = 2) -> float | None:
    """Median depth inside the path; falls back to the median around label_pos, then None."""
    height, width = depth.shape
    crop = rasterize_path(path or "", width, height)
    if crop:
        x0, y0, mask = crop
        inner = mask.astype(bool)
        if inset > 0:
            eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=inset).astype(bool)
            if eroded.any():
                inner = eroded
        if inner.any():
            return float(np.median(depth[y0:y0 + inner.shape[0], x0:x0 + inner.shape[1]][inner]))
    xy = _label_xy(label_pos)
    if xy and 0 <= xy[0] < width and 0 <= xy[1] < height:
        x, y = xy
        return float(np.median(depth[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]))
    return None
