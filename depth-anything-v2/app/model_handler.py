import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    def __init__(self, model_path: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()

        model_dir = Path(model_path)
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f"{model_dir / name} not found; run scripts/download_model.sh")

        self.processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
        )
        self.model.to(self.device).eval()

    def predict(self, image: Image.Image, input_size: int = 518) -> np.ndarray:
        """Return relative depth scores (H, W), with higher scores closer."""
        with self._lock, torch.inference_mode():
            inputs = self.processor(
                images=image, size={"height": input_size, "width": input_size}, return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            depth = self.processor.post_process_depth_estimation(
                outputs, target_sizes=[(image.height, image.width)],
            )[0]["predicted_depth"]
            return depth.reshape(image.height, image.width).float().cpu().numpy()
