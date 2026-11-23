from __future__ import annotations

import io
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

from sam2_monai.inference import get_predictor, segment_boxes, segment_image
from sam2_monai.medical import calculate_metrics, prepare_ground_truth, prepare_medical_image
from sam2_monai.text_grounding import detect_objects
from backend.storage import (
    create_output_context,
    register_dataset_item,
    save_segmentation,
    update_dataset_item_status,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get(
    "SAM2_CHECKPOINT",
    str(PROJECT_DIR / "checkpoints" / "sam2.1_hiera_tiny.pt"),
))
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
images_lock = threading.Lock()
inference_lock = threading.Lock()


@dataclass
class ImageSession:
    image: np.ndarray
    mode: str
    filename: str
    metadata: dict
    mask: np.ndarray | None = None
    score: float | None = None
    ground_truth: np.ndarray | None = None
    inference_seconds: float | None = None
    output_context: dict | None = None


images: dict[str, ImageSession] = {}
app = FastAPI(title="SAM 2 + MONAI Segmentation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:5174", "http://127.0.0.1:5174",
        "http://localhost:5175", "http://127.0.0.1:5175",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PointPrompt(BaseModel):
    x: float
    y: float
    label: Literal[0, 1]


class SegmentRequest(BaseModel):
    points: list[PointPrompt] = Field(default_factory=list)
    box: list[float] | None = None


class TextSegmentRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=200)
    threshold: float = Field(default=0.30, ge=0.05, le=0.95)


def _get_image(image_id: str) -> ImageSession:
    with images_lock:
        image_session = images.get(image_id)
    if image_session is None:
        raise HTTPException(status_code=404, detail="Image session not found. Upload the image again.")
    return image_session


async def _read_upload(upload: UploadFile) -> bytes:
    contents = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload is too large (maximum 256 MB).")
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return contents


def _png_response(image: np.ndarray) -> Response:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "checkpoint_found": CHECKPOINT.is_file(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/api/images")
async def upload_image(
    image: UploadFile = File(...),
    mode: Literal["general", "medical"] = Form(...),
    slice_index: int = Form(0),
    window: str = Form("percentile"),
    collection_id: str | None = Form(None, pattern=r"^[a-f0-9-]{1,64}$"),
    collection_name: str | None = Form(None, max_length=100),
    item_index: int = Form(1, ge=1),
    relative_path: str | None = Form(None, max_length=512),
) -> dict:
    contents = await _read_upload(image)
    filename = image.filename or "uploaded-image"
    if mode == "medical":
        try:
            image_array, metadata = prepare_medical_image(
                contents,
                filename,
                slice_index=slice_index,
                window=window,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        if filename.lower().endswith((".nii", ".nii.gz")):
            raise HTTPException(status_code=400, detail="NIfTI volumes must use Medical mode.")
        try:
            with Image.open(io.BytesIO(contents)) as opened_image:
                image_array = np.asarray(opened_image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Upload a valid PNG, JPEG, or TIFF image.") from exc
        metadata = {
            "format": "2D image",
            "width": int(image_array.shape[1]),
            "height": int(image_array.shape[0]),
            "slice_count": 1,
            "slice_index": 0,
        }

    image_id = uuid.uuid4().hex
    output_context = create_output_context(
        image_id,
        filename,
        collection_id,
        collection_name,
        item_index,
        relative_path,
        mode=mode,
    )
    saved_to = None
    if collection_id:
        try:
            saved_to = register_dataset_item(output_context, metadata)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not create dataset outputs: {exc}") from exc
    with images_lock:
        images[image_id] = ImageSession(
            image=image_array,
            mode=mode,
            filename=filename,
            metadata=metadata,
            output_context=output_context,
        )
    return {
        "image_id": image_id,
        "filename": filename,
        "mode": mode,
        **metadata,
        "saved_to": saved_to,
        "preview_url": f"/api/images/{image_id}/preview",
    }


@app.get("/api/images/{image_id}/preview")
def get_preview(image_id: str) -> Response:
    return _png_response(_get_image(image_id).image)


@app.post("/api/images/{image_id}/ground-truth")
async def upload_ground_truth(image_id: str, file: UploadFile = File(...)) -> dict:
    image_session = _get_image(image_id)
    if image_session.mode != "medical":
        raise HTTPException(status_code=400, detail="Ground-truth evaluation is available in Medical mode.")
    contents = await _read_upload(file)
    try:
        ground_truth = prepare_ground_truth(
            contents,
            file.filename or "ground-truth.png",
            slice_index=int(image_session.metadata["slice_index"]),
            expected_shape=image_session.image.shape[:2],
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    image_session.ground_truth = ground_truth
    metrics = (
        calculate_metrics(image_session.mask, ground_truth)
        if image_session.mask is not None
        else None
    )
    return {"ground_truth_loaded": True, "metrics": metrics}


@app.post("/api/images/{image_id}/segment")
def segment(image_id: str, request: SegmentRequest) -> dict:
    image_session = _get_image(image_id)
    height, width = image_session.image.shape[:2]
    if not request.points and request.box is None:
        raise HTTPException(status_code=400, detail="Add at least one point or draw a bounding box.")
    for point in request.points:
        if not 0 <= point.x < width or not 0 <= point.y < height:
            raise HTTPException(status_code=400, detail="Point prompts must be inside the image.")
    if request.box is not None:
        if len(request.box) != 4:
            raise HTTPException(status_code=400, detail="A bounding box needs four coordinates.")
        x0, y0, x1, y1 = request.box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise HTTPException(status_code=400, detail="Bounding box coordinates are outside the image.")
    if not CHECKPOINT.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"SAM 2 checkpoint was not found at {CHECKPOINT}.",
        )

    started = time.perf_counter()
    with inference_lock:
        predictor = get_predictor(CHECKPOINT)
        mask, score = segment_image(
            predictor,
            image_session.image,
            [point.model_dump() for point in request.points],
            request.box,
        )

    image_session.mask = mask
    image_session.score = score
    image_session.inference_seconds = time.perf_counter() - started
    metrics = (
        calculate_metrics(mask, image_session.ground_truth)
        if image_session.ground_truth is not None
        else None
    )
    try:
        saved_to = save_segmentation(
            image_session.image,
            mask,
            image_session.output_context,
            {
                "method": "point-box",
                "score": score,
                "inference_seconds": image_session.inference_seconds,
                "metadata": image_session.metadata,
                "points": [point.model_dump() for point in request.points],
                "box": request.box,
                "ground_truth": image_session.ground_truth,
            },
        )
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Segmentation ran but could not save its outputs: {exc}") from exc
    return {
        "score": score,
        "inference_seconds": image_session.inference_seconds,
        "metrics": metrics,
        "saved_to": saved_to,
        "mask_url": f"/api/images/{image_id}/mask.png",
        "overlay_url": f"/api/images/{image_id}/overlay.png",
    }


@app.post("/api/images/{image_id}/text-segment")
def text_segment(image_id: str, request: TextSegmentRequest) -> dict:
    image_session = _get_image(image_id)
    if image_session.mode != "general":
        raise HTTPException(
            status_code=400,
            detail="Text-guided object detection is intended for general images, not medical scans.",
        )
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Enter an object description, such as 'red apple'.")
    if not CHECKPOINT.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"SAM 2 checkpoint was not found at {CHECKPOINT}.",
        )

    started = time.perf_counter()
    try:
        with inference_lock:
            detections = detect_objects(image_session.image, prompt, request.threshold)
            if not detections:
                update_dataset_item_status(
                    image_session.output_context,
                    "no-match",
                    f"No objects matched '{prompt}'.",
                )
                raise HTTPException(
                    status_code=404,
                    detail=f"No objects matched '{prompt}'. Try a shorter or more general description.",
                )
            predictor = get_predictor(CHECKPOINT)
            mask, mask_scores = segment_boxes(
                predictor,
                image_session.image,
                [detection["box"] for detection in detections],
            )
    except HTTPException:
        raise
    except ImportError as exc:
        update_dataset_item_status(
            image_session.output_context,
            "failed",
            "Text prompting dependency is unavailable.",
        )
        raise HTTPException(
            status_code=503,
            detail="Text prompting needs Transformers. Install the updated SAM2-MONAI requirements and restart the API.",
        ) from exc
    except Exception as exc:
        update_dataset_item_status(
            image_session.output_context,
            "failed",
            f"Text-guided model could not start or run: {exc}",
        )
        raise HTTPException(
            status_code=503,
            detail=f"Text-guided model could not start or run: {exc}",
        ) from exc

    for detection, mask_score in zip(detections, mask_scores):
        detection["mask_score"] = mask_score
    image_session.mask = mask
    image_session.score = float(np.mean(mask_scores))
    image_session.inference_seconds = time.perf_counter() - started
    metrics = (
        calculate_metrics(mask, image_session.ground_truth)
        if image_session.ground_truth is not None
        else None
    )
    try:
        saved_to = save_segmentation(
            image_session.image,
            mask,
            image_session.output_context,
            {
                "method": "text",
                "prompt": prompt,
                "score": image_session.score,
                "inference_seconds": image_session.inference_seconds,
                "metadata": image_session.metadata,
                "detections": detections,
                "ground_truth": image_session.ground_truth,
            },
        )
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Segmentation ran but could not save its outputs: {exc}") from exc
    return {
        "prompt": prompt,
        "score": image_session.score,
        "inference_seconds": image_session.inference_seconds,
        "detections": detections,
        "metrics": metrics,
        "saved_to": saved_to,
        "mask_url": f"/api/images/{image_id}/mask.png",
        "overlay_url": f"/api/images/{image_id}/overlay.png",
    }


@app.post("/api/images/{image_id}/manual-mask")
async def save_manual_mask(image_id: str, file: UploadFile = File(...)) -> dict:
    image_session = _get_image(image_id)
    contents = await _read_upload(file)
    try:
        with Image.open(io.BytesIO(contents)) as pil_img:
            mask_arr = np.asarray(pil_img.convert("L")) > 127
            if mask_arr.shape != image_session.image.shape[:2]:
                pil_resized = pil_img.convert("L").resize(
                    (image_session.image.shape[1], image_session.image.shape[0]),
                    Image.NEAREST,
                )
                mask_arr = np.asarray(pil_resized) > 127
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid manual mask image: {exc}")

    image_session.mask = mask_arr
    image_session.score = 1.0
    image_session.inference_seconds = 0.0
    metrics = (
        calculate_metrics(mask_arr, image_session.ground_truth)
        if image_session.ground_truth is not None
        else None
    )
    try:
        saved_to = save_segmentation(
            image_session.image,
            mask_arr,
            image_session.output_context,
            {
                "method": "manual-brush",
                "score": 1.0,
                "inference_seconds": 0.0,
                "metadata": image_session.metadata,
                "ground_truth": image_session.ground_truth,
            },
        )
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save manual mask: {exc}")

    return {
        "method": "manual-brush",
        "score": 1.0,
        "inference_seconds": 0.0,
        "metrics": metrics,
        "saved_to": saved_to,
        "mask_url": f"/api/images/{image_id}/mask.png",
        "overlay_url": f"/api/images/{image_id}/overlay.png",
    }


@app.get("/api/images/{image_id}/mask.png")
def get_mask(image_id: str) -> Response:
    image_session = _get_image(image_id)
    if image_session.mask is None:
        raise HTTPException(status_code=404, detail="Run segmentation before downloading the mask.")
    return _png_response(image_session.mask * 255)


@app.get("/api/images/{image_id}/overlay.png")
def get_overlay(image_id: str) -> Response:
    image_session = _get_image(image_id)
    if image_session.mask is None:
        raise HTTPException(status_code=404, detail="Run segmentation before viewing the overlay.")
    overlay = np.zeros((*image_session.mask.shape, 4), dtype=np.uint8)
    overlay[image_session.mask.astype(bool)] = (30, 144, 255, 135)
    return _png_response(overlay)
