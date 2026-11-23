from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
_model_lock = threading.Lock()
_predictor: SAM2ImagePredictor | None = None
_current_device: str | None = None


def get_predictor(checkpoint: str | Path, device: str = "auto") -> SAM2ImagePredictor:
    global _predictor, _current_device
    target_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if _predictor is not None and _current_device == target_device:
        return _predictor
    with _model_lock:
        if _predictor is None or _current_device != target_device:
            model = build_sam2(CONFIG, str(checkpoint), device=target_device)
            _predictor = SAM2ImagePredictor(model)
            _current_device = target_device
    return _predictor


def segment_image(
    predictor: SAM2ImagePredictor,
    image: np.ndarray,
    points: list[dict[str, float | int]],
    box: list[float] | None,
) -> tuple[np.ndarray, float]:
    point_coords = None
    point_labels = None
    if points:
        point_coords = np.asarray(
            [[point["x"], point["y"]] for point in points],
            dtype=np.float32,
        )
        point_labels = np.asarray([point["label"] for point in points], dtype=np.int32)
    input_box = None if box is None else np.asarray(box, dtype=np.float32)

    with torch.inference_mode():
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=input_box,
            multimask_output=True,
        )
    best_index = int(np.argmax(scores))
    return np.asarray(masks[best_index], dtype=np.uint8), float(scores[best_index])


def segment_boxes(
    predictor: SAM2ImagePredictor,
    image: np.ndarray,
    boxes: list[list[float]],
) -> tuple[np.ndarray, list[float]]:
    if not boxes:
        return np.zeros(image.shape[:2], dtype=np.uint8), []
    combined_mask = np.zeros(image.shape[:2], dtype=bool)
    mask_scores: list[float] = []
    with torch.inference_mode():
        predictor.set_image(image)
        for box in boxes:
            masks, scores, _ = predictor.predict(
                box=np.asarray(box, dtype=np.float32),
                multimask_output=True,
            )
            best_index = int(np.argmax(scores))
            combined_mask |= np.asarray(masks[best_index], dtype=bool)
            mask_scores.append(float(scores[best_index]))
    return np.asarray(combined_mask, dtype=np.uint8), mask_scores
