"""Re-sample each section's color from the image."""
import cv2
import numpy as np

from .color import _region_color_stats, _to_hex
from .svg_raster import rasterize_path

SAMPLING_METHODS = ("trimmed", "kmeans", "dominant")


def _lab_to_hex(lab) -> str:
    rgb = cv2.cvtColor(np.asarray(lab, np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)
    return _to_hex(np.clip(rgb * 255, 0, 255))


def _trimmed_median(lab: np.ndarray, low: float, high: float) -> str:
    """Drop the darkest `low` and brightest `high` share by L (shadows, highlights), then take the Lab median."""
    lightness = lab[:, 0]
    lo, hi = np.percentile(lightness, [low * 100, 100 - high * 100])
    kept = lab[(lightness >= lo) & (lightness <= hi)]
    return _lab_to_hex(np.median(kept if len(kept) else lab, axis=0))


def _kmeans_major(lab: np.ndarray, k: int = 3) -> str:
    if len(lab) < k:
        return _lab_to_hex(np.median(lab, axis=0))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(
        np.ascontiguousarray(lab, np.float32), k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    return _lab_to_hex(centers[np.bincount(labels.ravel()).argmax()])


def _label_xy(label_pos: str) -> tuple[int, int] | None:
    try:
        x, y = (float(v) for v in str(label_pos or "").split()[:2])
    except ValueError:
        return None
    return int(x), int(y)


class Sampler:
    def __init__(self, image: np.ndarray, method: str, inset: int, trim_dark: float, trim_bright: float):
        self.image = image
        self.lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) if method != "dominant" else None
        self.method = method
        self.inset = inset
        self.trim_dark = trim_dark
        self.trim_bright = trim_bright

    def sample(self, path: str, label_pos: str) -> str:
        """Color inside the path; falls back to the pixel at label_pos, then ""."""
        height, width = self.image.shape[:2]
        crop = rasterize_path(path or "", width, height)
        if crop:
            x0, y0, mask = crop
            inner = mask.astype(bool)
            if self.inset > 0:
                eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=self.inset).astype(bool)
                if eroded.any():
                    inner = eroded
            if inner.any():
                window = (slice(y0, y0 + inner.shape[0]), slice(x0, x0 + inner.shape[1]))
                if self.method == "dominant":
                    return _to_hex(_region_color_stats(self.image[window], inner, 0)[0])
                lab = self.lab[window][inner]
                if self.method == "kmeans":
                    return _kmeans_major(lab)
                return _trimmed_median(lab, self.trim_dark, self.trim_bright)
        xy = _label_xy(label_pos)
        if xy and 0 <= xy[0] < width and 0 <= xy[1] < height:
            return _to_hex(self.image[xy[1], xy[0]])
        return ""
