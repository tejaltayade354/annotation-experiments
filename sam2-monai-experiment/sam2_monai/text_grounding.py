from __future__ import annotations

import os
import threading

import numpy as np
import torch
from PIL import Image


MODEL_ID = os.environ.get(
    "GROUNDING_DINO_MODEL",
    "IDEA-Research/grounding-dino-tiny",
)
_model_lock = threading.Lock()
_processor = None
_model = None
_device = "cpu"


def _get_detector():
    global _processor, _model, _device
    if _model is not None:
        return _processor, _model, _device
    with _model_lock:
        if _model is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            _device = "cuda" if torch.cuda.is_available() else "cpu"
            _processor = AutoProcessor.from_pretrained(MODEL_ID)
            _model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(_device)
            _model.eval()
    return _processor, _model, _device


def detect_objects(
    image: np.ndarray,
    text_prompt: str,
    threshold: float = 0.30,
) -> list[dict]:
    processor, model, device = _get_detector()
    height, width = image.shape[:2]
    normalized_prompt = text_prompt.strip().rstrip(".") + "."
    inputs = processor(
        images=Image.fromarray(image),
        text=normalized_prompt,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=min(threshold, 0.25),
        target_sizes=[(height, width)],
    )[0]
    boxes = results["boxes"].detach().cpu().tolist()
    scores = results["scores"].detach().cpu().tolist()
    labels = results["text_labels"] if "text_labels" in results else results["labels"]
    return [
        {
            "box": [float(coordinate) for coordinate in box],
            "score": float(score),
            "label": str(label),
        }
        for box, score, label in zip(boxes, scores, labels)
    ]
