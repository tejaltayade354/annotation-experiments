#!/usr/bin/env python3
"""Run SAM 2 on a MONAI-normalized medical 2D image or NIfTI slice."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from PIL import Image
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from sam2_monai.inference import get_predictor, segment_image
from sam2_monai.medical import calculate_metrics, prepare_ground_truth, prepare_medical_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM 2 medical 2D segmentation")
    parser.add_argument("--image", required=True, help="2D image or .nii/.nii.gz volume")
    parser.add_argument("--slice-index", type=int, default=0, help="NIfTI slice along axis 2")
    parser.add_argument(
        "--window",
        choices=["percentile", "ct-soft-tissue", "ct-lung"],
        default="percentile",
    )
    parser.add_argument("--points", help="Point coordinates: 'x,y;x,y'")
    parser.add_argument("--point-labels", help="Point labels: '1,0' (1=foreground)")
    parser.add_argument("--box", help="Bounding box: 'x_min,y_min,x_max,y_max'")
    parser.add_argument("--ground-truth", help="Optional 2D or NIfTI binary ground-truth mask")
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_DIR / "checkpoints" / "sam2.1_hiera_tiny.pt"),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device: 'auto' (detects CUDA or falls back to CPU), 'cpu', or 'cuda'",
    )
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image was not found: {image_path}")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM 2 checkpoint was not found: {checkpoint}")

    image, metadata = prepare_medical_image(
        image_path.read_bytes(),
        image_path.name,
        slice_index=args.slice_index,
        window=args.window,
    )
    points = []
    if args.points:
        if not args.point_labels:
            raise ValueError("--point-labels is required when --points is provided.")
        coordinates = [[float(v) for v in point.split(",")] for point in args.points.split(";")]
        labels = [int(value) for value in args.point_labels.split(",")]
        if len(coordinates) != len(labels) or any(len(point) != 2 for point in coordinates):
            raise ValueError("Each point needs an x,y coordinate and a matching label.")
        points = [
            {"x": coordinate[0], "y": coordinate[1], "label": label}
            for coordinate, label in zip(coordinates, labels)
        ]
    box = [float(value) for value in args.box.split(",")] if args.box else None
    if box is not None and len(box) != 4:
        raise ValueError("--box must contain x_min,y_min,x_max,y_max.")
    if not points and box is None:
        raise ValueError("Specify at least one --points prompt or a --box.")

    predictor = get_predictor(checkpoint, device=args.device)
    started = time.perf_counter()
    mask, score = segment_image(predictor, image, points, box)
    inference_seconds = time.perf_counter() - started

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{image_path.stem}_slice{args.slice_index}"
    mask_path = output_dir / f"{stem}_mask.png"
    Image.fromarray(mask * 255).save(mask_path)

    overlay = Image.fromarray(image)
    color_mask = np.zeros((*mask.shape, 4), dtype=np.uint8)
    color_mask[mask.astype(bool)] = (30, 144, 255, 135)
    overlay = Image.alpha_composite(overlay.convert("RGBA"), Image.fromarray(color_mask))
    overlay_path = output_dir / f"{stem}_overlay.png"
    overlay.save(overlay_path)

    result = {
        **metadata,
        "source_image": image_path.name,
        "checkpoint": checkpoint.name,
        "device": args.device,
        "score": score,
        "inference_seconds": inference_seconds,
        "mask": str(mask_path),
        "overlay": str(overlay_path),
    }
    if args.ground_truth:
        ground_truth_path = Path(args.ground_truth)
        ground_truth = prepare_ground_truth(
            ground_truth_path.read_bytes(),
            ground_truth_path.name,
            args.slice_index,
            expected_shape=mask.shape,
        )
        result.update(calculate_metrics(mask, ground_truth))
    results_path = output_dir / "results.csv"
    fields = [
        "source_image",
        "slice_index",
        "window",
        "score",
        "inference_seconds",
        "dice",
        "iou",
        "mask",
        "overlay",
    ]
    with results_path.open("a", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=fields)
        if results_file.tell() == 0:
            writer.writeheader()
        writer.writerow({field: result.get(field, "NA") for field in fields})
    result["results_csv"] = str(results_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
