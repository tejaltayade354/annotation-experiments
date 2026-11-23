from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image
from monai.transforms import ScaleIntensityRange


CT_WINDOWS = {
    "ct-soft-tissue": (-160.0, 240.0),
    "ct-lung": (-1000.0, 400.0),
}


def _read_nifti(contents: bytes, filename: str) -> np.ndarray:
    suffix = ".nii.gz" if filename.lower().endswith(".nii.gz") else ".nii"
    with tempfile.TemporaryDirectory() as temporary_directory:
        path = Path(temporary_directory) / f"upload{suffix}"
        path.write_bytes(contents)
        volume = nib.as_closest_canonical(nib.load(str(path)))
        return np.asarray(volume.dataobj)


def _read_slice(
    contents: bytes,
    filename: str,
    slice_index: int,
    allow_single_slice_index: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    lower_name = filename.lower()
    if lower_name.endswith((".nii", ".nii.gz")):
        data = _read_nifti(contents, filename)
        if data.ndim == 2:
            if slice_index not in (0,) and not allow_single_slice_index:
                raise ValueError("A 2D NIfTI image only has slice index 0.")
            image_slice = data
            slice_count = 1
        elif data.ndim == 3:
            slice_count = data.shape[2]
            if not 0 <= slice_index < slice_count:
                raise ValueError(f"Slice index must be between 0 and {slice_count - 1}.")
            image_slice = data[:, :, slice_index].T
        else:
            raise ValueError("Only 2D images and 3D NIfTI volumes are supported.")
        return image_slice, {
            "format": "NIfTI",
            "volume_shape": list(data.shape),
            "slice_count": slice_count,
            "slice_index": slice_index,
        }

    with Image.open(io.BytesIO(contents)) as image:
        image_slice = np.asarray(image.convert("F"), dtype=np.float32)
    if image_slice.ndim != 2:
        raise ValueError("Medical raster images must be single-channel 2D images.")
    if slice_index != 0 and not allow_single_slice_index:
        raise ValueError("A 2D image only has slice index 0.")
    return image_slice, {
        "format": "2D image",
        "volume_shape": list(image_slice.shape),
        "slice_count": 1,
        "slice_index": 0,
    }


def normalize_medical_slice(image_slice: np.ndarray, window: str) -> np.ndarray:
    finite_pixels = np.nan_to_num(
        np.asarray(image_slice, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if window in CT_WINDOWS:
        low, high = CT_WINDOWS[window]
    elif window == "percentile":
        low, high = np.percentile(finite_pixels, (1.0, 99.0))
    else:
        raise ValueError("Window must be ct-soft-tissue, ct-lung, or percentile.")

    if high <= low:
        return np.zeros(finite_pixels.shape, dtype=np.uint8)
    scaled = ScaleIntensityRange(
        a_min=float(low),
        a_max=float(high),
        b_min=0.0,
        b_max=255.0,
        clip=True,
    )(finite_pixels)
    return np.asarray(scaled, dtype=np.uint8)


def prepare_medical_image(
    contents: bytes,
    filename: str,
    slice_index: int = 0,
    window: str = "percentile",
) -> tuple[np.ndarray, dict[str, Any]]:
    image_slice, metadata = _read_slice(contents, filename, slice_index)
    normalized = normalize_medical_slice(image_slice, window)
    metadata["window"] = window
    metadata["height"], metadata["width"] = normalized.shape
    return np.repeat(normalized[:, :, None], 3, axis=2), metadata


def prepare_ground_truth(
    contents: bytes,
    filename: str,
    slice_index: int,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    ground_truth, _ = _read_slice(
        contents,
        filename,
        slice_index,
        allow_single_slice_index=True,
    )
    if ground_truth.shape != expected_shape:
        pil_mask = Image.fromarray(np.asarray(ground_truth != 0, dtype=np.uint8) * 255)
        resized_mask = pil_mask.resize((expected_shape[1], expected_shape[0]), Image.NEAREST)
        ground_truth = np.asarray(resized_mask)
    return np.asarray(ground_truth != 0, dtype=bool)


def calculate_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    predicted = np.asarray(prediction, dtype=bool)
    expected = np.asarray(ground_truth, dtype=bool)
    if predicted.shape != expected.shape:
        raise ValueError("Prediction and ground-truth masks must have matching dimensions.")
    intersection = int(np.logical_and(predicted, expected).sum())
    predicted_count = int(predicted.sum())
    expected_count = int(expected.sum())
    union = int(np.logical_or(predicted, expected).sum())
    dice_denominator = predicted_count + expected_count
    return {
        "dice": 1.0 if dice_denominator == 0 else 2.0 * intersection / dice_denominator,
        "iou": 1.0 if union == 0 else intersection / union,
    }
