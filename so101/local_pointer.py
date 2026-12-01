"""Local open-weight object pointing using Microsoft Florence-2 (0.23B).

Runs 100% offline on Apple Silicon (MPS), 4 GB CUDA GPUs, or CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


@dataclass(frozen=True)
class PointDetection:
    label: str
    cx_px: float
    cy_px: float
    cx_norm: float  # [0, 1]
    cy_norm: float  # [0, 1]
    bbox_xyxy: tuple[float, float, float, float]


def _resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LocalFlorencePointer:
    """Phrase-grounding pointer for localizing targets (e.g., 'bag clip', 'bowl')."""

    TASK_PROMPT = "<CAPTION_TO_PHRASE_GROUNDING>"

    def __init__(
        self,
        model_id: str = "microsoft/Florence-2-base",
        device: str | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def locate(self, rgb_uint8: np.ndarray, phrase: str) -> list[PointDetection]:
        """Return grounded bounding boxes and center points for ``phrase`` in ``rgb_uint8``."""
        h, w = rgb_uint8.shape[:2]
        pil_img = Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8), mode="RGB")
        prompt = f"{self.TASK_PROMPT}{phrase}"

        inputs = self.processor(text=prompt, images=pil_img, return_tensors="pt")
        inputs = {
            k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }

        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=128,
            num_beams=3,
            do_sample=False,
        )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            generated_text,
            task=self.TASK_PROMPT,
            image_size=(w, h),
        )
        res = parsed.get(self.TASK_PROMPT, {})
        bboxes = res.get("bboxes", [])
        labels = res.get("labels", [])

        detections: list[PointDetection] = []
        for bbox, label in zip(bboxes, labels):
            x1, y1, x2, y2 = [float(c) for c in bbox]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            detections.append(
                PointDetection(
                    label=str(label),
                    cx_px=cx,
                    cy_px=cy,
                    cx_norm=cx / max(w, 1),
                    cy_norm=cy / max(h, 1),
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return detections
