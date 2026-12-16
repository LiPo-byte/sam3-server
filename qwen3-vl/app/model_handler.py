import logging
import os
import threading
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

logger = logging.getLogger("qwen3-vl")

REQUIRED_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)


class Qwen3VLCaptioner:
    def __init__(self, model_path: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._lock = threading.Lock()

        for name in REQUIRED_FILES:
            path = os.path.join(model_path, name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} not found; run scripts/download_model.sh")

        start = time.time()
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=self.dtype, local_files_only=True, use_safetensors=True,
        ).to(self.device).eval()
        logger.info("Qwen3-VL loaded from %s on %s (%s) in %.1fs",
                    model_path, self.device, self.dtype, time.time() - start)

    def generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 512) -> str:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        with self._lock, torch.inference_mode():
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.model.device)
            generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = generated[:, inputs["input_ids"].shape[1]:]
            text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
            return text.strip()
