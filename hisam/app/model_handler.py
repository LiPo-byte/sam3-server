import logging
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from hi_sam.modeling.build import model_registry
from hi_sam.modeling.predictor import SamPredictor

logger = logging.getLogger("hisam")

SAM_BACKBONES = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}
# Sliding window of the official demo (--patch_mode), tuned on HierText
PATCH_SIZE = 512
PATCH_STRIDE = 384


def _load(path: str) -> dict:
    with open(path, "rb") as f:
        return torch.load(f, map_location="cpu")


def _window_starts(length: int) -> list[int]:
    if length <= PATCH_SIZE:
        return [0]
    starts = list(range(0, length - PATCH_SIZE, PATCH_STRIDE))
    return starts + [length - PATCH_SIZE]


class HiSamSegmenter:
    def __init__(self, model_path: str, checkpoint: str, model_type: str = "vit_l", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        if model_type not in SAM_BACKBONES:
            raise ValueError(f"model_type must be one of {list(SAM_BACKBONES)}, got {model_type}")

        checkpoint = os.path.join(model_path, checkpoint)
        sam_path = os.path.join(model_path, SAM_BACKBONES[model_type])
        for path in (checkpoint, sam_path):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} not found")

        start = time.time()
        args = SimpleNamespace(checkpoint=None, model_type=model_type, hier_det=False, attn_layers=1, prompt_len=12)
        model = model_registry[model_type](args)

        state_dict = _load(checkpoint)
        if isinstance(state_dict.get("model"), dict):
            state_dict = state_dict["model"]
        # Hi-SAM checkpoints ship without the frozen SAM ViT encoder; fill the missing keys from SAM
        for key, value in _load(sam_path).items():
            state_dict.setdefault(key, value)
        info = model.load_state_dict(state_dict, strict=False)
        if info.missing_keys:
            logger.warning("Hi-SAM missing %d keys, e.g. %s", len(info.missing_keys), info.missing_keys[:5])

        self.predictor = SamPredictor(model.to(self.device).eval())
        logger.info("Hi-SAM %s loaded from %s on %s in %.1fs",
                    model_type, checkpoint, self.device, time.time() - start)

    def _logits(self, rgb: np.ndarray) -> np.ndarray:
        self.predictor.set_image(np.ascontiguousarray(rgb))
        _, hr_logits, _, _ = self.predictor.predict(multimask_output=False, return_logits=True)
        return hr_logits[0].astype(np.float32)

    def segment(self, image: Image.Image, patch_mode: bool = False, mask_threshold: float = 0.5) -> np.ndarray:
        """Return the text stroke mask (H, W) uint8 at the original image size."""
        rgb = np.asarray(image.convert("RGB"))
        with self._lock, torch.inference_mode():
            if not patch_mode:
                logits = self._logits(rgb)
            else:
                h, w = rgb.shape[:2]
                logits = np.zeros((h, w), np.float32)
                count = np.zeros((h, w), np.float32)
                for y0 in _window_starts(h):
                    for x0 in _window_starts(w):
                        ys, xs = slice(y0, y0 + PATCH_SIZE), slice(x0, x0 + PATCH_SIZE)
                        logits[ys, xs] += self._logits(rgb[ys, xs])
                        count[ys, xs] += 1
                logits /= count

        t = min(max(mask_threshold, 1e-6), 1 - 1e-6)
        return (logits > math.log(t / (1 - t))).astype(np.uint8)
