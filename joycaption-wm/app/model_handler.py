import logging
import os
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from PIL import Image
from transformers import Owlv2Config, Owlv2VisionModel

logger = logging.getLogger("joycaption-wm")

OWL_SIZE = 960
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class DetectorModelOwl(nn.Module):
    """JoyCaption OWLv2 watermark classifier; layer names must match far5y1y5-8000.pt."""

    def __init__(self, vision_config, n_hidden: int = 768):
        super().__init__()
        self.owl = Owlv2VisionModel(vision_config)
        self.dropout1 = nn.Dropout(0.0)
        self.ln1 = nn.LayerNorm(n_hidden, eps=1e-5)
        self.linear1 = nn.Linear(n_hidden, n_hidden * 2)
        self.act1 = nn.GELU()
        self.dropout2 = nn.Dropout(0.0)
        self.ln2 = nn.LayerNorm(n_hidden * 2, eps=1e-5)
        self.linear2 = nn.Linear(n_hidden * 2, 2)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.owl(pixel_values=pixel_values).last_hidden_state
        x = self.act1(self.linear1(self.ln1(self.dropout1(x))))
        x, _ = self.dropout2(x).max(dim=1)
        return self.linear2(self.ln2(x))


class JoyCaptionWatermark:
    def __init__(self, model_dir: str, yolo_path: str | None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()

        owl_config = os.path.join(model_dir, "owlv2", "config.json")
        owl_weights = os.path.join(model_dir, "far5y1y5-8000.pt")
        for path in (owl_config, owl_weights):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} not found")

        start = time.time()
        vision_config = Owlv2Config.from_pretrained(os.path.dirname(owl_config)).vision_config
        classifier = DetectorModelOwl(vision_config)
        classifier.load_state_dict(torch.load(owl_weights, map_location="cpu", weights_only=True))
        self.classifier = classifier.to(self.device).eval()

        self.yolo = None
        if yolo_path:
            if not os.path.isfile(yolo_path):
                raise FileNotFoundError(f"{yolo_path} not found")
            from ultralytics import YOLO
            self.yolo = YOLO(yolo_path)
        logger.info("joycaption watermark loaded from %s (yolo=%s) on %s in %.1fs",
                    model_dir, bool(self.yolo), self.device, time.time() - start)

    def classify(self, image: Image.Image) -> tuple[int, float]:
        """Return (label, score). label 1 is watermarked, 0 is clean."""
        return self.classify_batch([image])[0]

    def classify_batch(self, images: list[Image.Image], batch_size: int = 4) -> list[tuple[int, float]]:
        """classify() for several images, run batch_size at a time to bound GPU memory."""
        tensors = []
        for image in images:
            side = max(image.size)
            padded = Image.new("RGB", (side, side), (128, 128, 128))
            padded.paste(image, (0, 0))
            # Bicubic matches the upstream preprocessing the classifier was tuned on
            pixels = TVF.pil_to_tensor(padded.resize((OWL_SIZE, OWL_SIZE), Image.BICUBIC)) / 255.0
            tensors.append(TVF.normalize(pixels, CLIP_MEAN, CLIP_STD))

        results = []
        with self._lock, torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            for i in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[i:i + batch_size]).to(self.device)
                for probs in F.softmax(self.classifier(batch).float(), dim=1):
                    label = int(torch.argmax(probs).item())
                    results.append((label, round(float(probs[label]), 4)))
        return results

    def detect_boxes(self, image: Image.Image, conf: float, imgsz: int, augment: bool) -> list[tuple[list[int], float]]:
        """Return [(box[x1, y1, x2, y2], score)] from the YOLO model, empty when it is disabled."""
        return self.detect_boxes_batch([image], conf, imgsz, augment)[0]

    def detect_boxes_batch(self, images: list[Image.Image], conf: float, imgsz: int, augment: bool,
                           batch_size: int = 4) -> list[list[tuple[list[int], float]]]:
        """detect_boxes() for several images; each list holds boxes in that image's own pixels."""
        if self.yolo is None:
            return [[] for _ in images]
        results = []
        with self._lock:
            for i in range(0, len(images), batch_size):
                results += self.yolo(images[i:i + batch_size], imgsz=imgsz, conf=conf, iou=0.5,
                                     augment=augment, device=self.device, verbose=False)
        out = []
        for result in results:
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            out.append([([round(v) for v in box], round(score, 4)) for box, score in zip(boxes, scores)])
        return out
