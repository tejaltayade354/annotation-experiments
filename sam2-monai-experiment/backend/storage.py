from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sam2_monai.medical import calculate_metrics

PROJECT_DIR = Path(__file__).resolve().parents[1]
GENERAL_OUTPUT_ROOT = PROJECT_DIR / "general-2d" / "outputs"
MEDICAL_OUTPUT_ROOT = PROJECT_DIR / "medical-2d" / "outputs"

_storage_lock = threading.Lock()


def _safe_name(value: str, fallback: str) -> str:
    name = Path(value.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return (name or fallback)[:100]


def get_output_root(mode: str) -> Path:
    return MEDICAL_OUTPUT_ROOT if mode == "medical" else GENERAL_OUTPUT_ROOT


def create_output_context(
    image_id: str,
    filename: str,
    collection_id: str | None,
    collection_name: str | None,
    item_index: int,
    relative_path: str | None = None,
    mode: str = "general",
) -> dict[str, Any]:
    safe_mode = "medical" if mode == "medical" else "general"
    mode_root = get_output_root(safe_mode)
    stem = Path(filename.replace("\\", "/")).stem or "image"
    safe_stem = _safe_name(stem, "image")

    if collection_id:
        safe_coll_name = _safe_name(collection_name or "dataset", "dataset")
        collection_dir = mode_root / "datasets" / f"{safe_coll_name}_{collection_id[:8]}"
        item_dir_name = f"{item_index:04d}_{safe_stem}"
        item_dir = collection_dir / "images" / item_dir_name
        return {
            "kind": "dataset",
            "mode": safe_mode,
            "directory": item_dir,
            "collection_directory": collection_dir,
            "collection_id": collection_id,
            "collection_name": safe_coll_name,
            "item_index": item_index,
            "filename": Path(filename.replace("\\", "/")).name,
            "relative_path": "/".join(
                part for part in (relative_path or filename).replace("\\", "/").split("/")
                if part not in ("", ".", "..")
            ),
        }

    # Clean human-readable single output directory
    single_dir = mode_root / "single" / safe_stem
    return {
        "kind": "single",
        "mode": safe_mode,
        "directory": single_dir,
        "filename": Path(filename.replace("\\", "/")).name,
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


def register_dataset_item(context: dict[str, Any], metadata: dict[str, Any]) -> str:
    directory: Path = context["collection_directory"]
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    with _storage_lock:
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {"dataset_name": context["collection_name"], "items": []}
        else:
            manifest = {
                "dataset_name": context["collection_name"],
                "items": [],
            }
        manifest["items"].append({
            "index": context["item_index"],
            "filename": context["relative_path"],
            "status": "uploaded",
            "metadata": metadata,
        })
        _write_json(manifest_path, manifest)
    root = get_output_root(context["mode"])
    return str(manifest_path.relative_to(root))


def update_dataset_item_status(
    context: dict[str, Any],
    status: str,
    error: str | None = None,
) -> None:
    if context["kind"] != "dataset":
        return
    manifest_path = context["collection_directory"] / "manifest.json"
    if not manifest_path.exists():
        return
    with _storage_lock:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("items", []):
                if item["index"] == context["item_index"]:
                    item["status"] = status
                    if error:
                        item["error"] = error
                    break
            _write_json(manifest_path, manifest)
        except Exception:
            pass


def save_segmentation(
    image: np.ndarray,
    mask: np.ndarray,
    context: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    output_dir: Path = context["directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = output_dir / "mask.png"
    mask_npy_path = output_dir / "mask.npy"
    overlay_path = output_dir / "overlay.png"

    # Save PNG binary mask (0 and 255)
    binary_mask = (np.asarray(mask, dtype=np.uint8) * 255)
    Image.fromarray(binary_mask).save(mask_path)

    # Save NumPy array
    np.save(mask_npy_path, np.asarray(mask, dtype=np.uint8))

    # Save Visual Overlay
    base = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGBA")
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[np.asarray(mask, dtype=bool)] = (30, 144, 255, 135)
    Image.alpha_composite(base, Image.fromarray(overlay)).save(overlay_path)

    result = {
        **metadata,
        "source_image": context["filename"],
        "mask_png": "mask.png",
        "mask_npy": "mask.npy",
        "overlay": "overlay.png",
    }
    if context.get("relative_path"):
        result["source_relative_path"] = context["relative_path"]
    if result.get("ground_truth") is not None:
        result["metrics"] = calculate_metrics(mask, result.pop("ground_truth"))
    _write_json(output_dir / "result.json", result)

    root = get_output_root(context["mode"])
    try:
        relative_result = str(output_dir.relative_to(root))
    except ValueError:
        relative_result = str(output_dir)

    if context["kind"] == "dataset":
        manifest_path = context["collection_directory"] / "manifest.json"
        if manifest_path.exists():
            with _storage_lock:
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    for item in manifest.get("items", []):
                        if item["index"] == context["item_index"]:
                            item.update({
                                "status": "segmented",
                                "outputs": {
                                    "directory": relative_result,
                                    "mask": f"{relative_result}/mask.png",
                                    "overlay": f"{relative_result}/overlay.png",
                                    "result": f"{relative_result}/result.json",
                                },
                                "prompt": metadata.get("prompt"),
                                "detections": metadata.get("detections"),
                            })
                            break
                    _write_json(manifest_path, manifest)
                except Exception:
                    pass

    return relative_result
