import logging
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import functional as TF
from transformers import AutoModelForImageSegmentation

logger = logging.getLogger("birefnet")

# BiRefNet_dynamic is trained on arbitrary shapes from 256 to 2304, so the aspect ratio is kept.
# The long side is scaled to MAX_SIDE, both sides snap to multiples of 32, and the mask is resized back.
MAX_SIDE = int(os.environ.get("BIREFNET_MAX_SIDE", "1024"))
MIN_SIDE = 256


def _input_size(width: int, height: int) -> tuple[int, int]:
    scale = MAX_SIDE / max(width, height)
    return tuple(max(MIN_SIDE, round(side * scale / 32) * 32) for side in (width, height))


def _mean_blur(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """cv2.blur equivalent. Even kernels use the same asymmetric pad as the official demo."""
    if kernel_size % 2 == 0:
        pad_l = kernel_size // 2 - 1
        pad_r = kernel_size // 2
        pad_t = kernel_size // 2 - 1
        pad_b = kernel_size // 2
    else:
        pad_l = pad_r = pad_t = pad_b = kernel_size // 2
    x = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, count_include_pad=False)


def _blur_fusion(image, fg, bg, alpha, radius: int):
    blurred_alpha = _mean_blur(alpha, radius)
    blurred_fg = _mean_blur(fg * alpha, radius) / (blurred_alpha + 1e-5)
    blurred_bg = _mean_blur(bg * (1 - alpha), radius) / ((1 - blurred_alpha) + 1e-5)
    fg = blurred_fg + alpha * (image - alpha * blurred_fg - (1 - alpha) * blurred_bg)
    return fg.clamp(0, 1), blurred_bg


def _refine_foreground(image: Image.Image, mask: Image.Image, device: str) -> Image.Image:
    """Remove background color spill on the foreground RGB. Alpha is applied by the caller."""
    rgb = TF.to_tensor(image).unsqueeze(0).to(device)
    alpha = TF.to_tensor(mask).unsqueeze(0).to(device)
    fg, blurred_bg = _blur_fusion(rgb, rgb, rgb, alpha, 90)
    fg, _ = _blur_fusion(rgb, fg, blurred_bg, alpha, 6)
    pixels = fg.squeeze(0).mul(255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    return Image.fromarray(pixels, "RGB")


class BiRefNetSegmenter:
    def __init__(self, model_path: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._lock = threading.Lock()
        if not os.path.isfile(os.path.join(model_path, "model.safetensors")):
            raise FileNotFoundError(f"model.safetensors not found in {model_path}")

        torch.set_float32_matmul_precision("high")
        start = time.time()
        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
        ).to(self.device).eval()
        if self.dtype == torch.float16:
            self.model.half()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        logger.info("BiRefNet loaded from %s on %s (%s) in %.1fs, max side %d",
                    model_path, self.device, self.dtype, time.time() - start, MAX_SIDE)

    def _predict_mask(self, rgb: Image.Image) -> Image.Image:
        """Subject probability as an L image at the original size. Caller holds the lock and inference_mode."""
        resized = rgb.resize(_input_size(*rgb.size), Image.Resampling.BILINEAR)
        batch = self.transform(resized).unsqueeze(0).to(self.device, self.dtype)
        output = self.model(batch)
        pred = output[-1] if isinstance(output, (list, tuple)) else output
        pred = pred.sigmoid().float().cpu()[0].squeeze()
        return transforms.ToPILImage()(pred).resize(rgb.size)

    def subject_mask(self, image: Image.Image) -> np.ndarray:
        """Subject probability (H, W) in 0-1 at the original size, the same mask /matting uses as alpha."""
        rgb = image.convert("RGB")
        with self._lock, torch.inference_mode():
            mask = self._predict_mask(rgb)
        return np.asarray(mask, dtype=np.float32) / 255

    def separate(self, image: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Return (foreground, background) as RGBA images at the original size.

        Foreground RGB is decontaminated. Background keeps the original pixels.
        The two alpha channels are complements.
        """
        rgb = image.convert("RGB")
        with self._lock, torch.inference_mode():
            mask = self._predict_mask(rgb)
            foreground_rgb = _refine_foreground(rgb, mask, self.device)

        foreground = foreground_rgb.convert("RGBA")
        foreground.putalpha(mask)
        background = rgb.convert("RGBA")
        background.putalpha(ImageOps.invert(mask))
        return foreground, background
