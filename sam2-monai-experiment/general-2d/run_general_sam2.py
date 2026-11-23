#!/usr/bin/env python3
"""
General 2D Image Segmentation using Meta SAM 2.1 (Hiera Tiny Checkpoint).

Pipeline 1: Natural 2D Image Segmentation
- Loads natural 2D images (RGB)
- Supports Point Prompts and Bounding-Box Prompts
- Computes binary segmentation masks (.png and .npy)
- Generates visual overlays with prompt markers
- Measures model loading and inference latencies separately
- Records metrics and execution metadata to CSV
"""

import os
import sys
import time
import argparse
import csv
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def parse_args():
    parser = argparse.ArgumentParser(description="SAM 2.1 General 2D Image Segmentation")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to input 2D image. Defaults to first image in data/ directory."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to SAM 2.1 checkpoint. Defaults to ../checkpoints/sam2.1_hiera_tiny.pt"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sam2.1/sam2.1_hiera_t.yaml",
        help="Model config path relative to sam2 package (default: configs/sam2.1/sam2.1_hiera_t.yaml)"
    )
    parser.add_argument(
        "--prompt-type",
        choices=["point", "box", "both"],
        default="both",
        help="Type of prompt to apply: point, box, or both (default: both)"
    )
    parser.add_argument(
        "--points",
        type=str,
        default=None,
        help="Point coordinates formatted as 'x1,y1;x2,y2' (e.g. '250,200;100,50')"
    )
    parser.add_argument(
        "--point-labels",
        type=str,
        default=None,
        help="Point labels formatted as '1,0' (1=foreground, 0=background)"
    )
    parser.add_argument(
        "--box",
        type=str,
        default=None,
        help="Bounding box formatted as 'x_min,y_min,x_max,y_max'"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Defaults to general-2d/outputs/"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device: auto (detects CUDA or falls back to CPU), cpu, or cuda"
    )
    return parser.parse_args()


def load_model(config_path: str, checkpoint_path: str, device: str = "cpu"):
    """
    Load official SAM 2 model and initialize SAM2ImagePredictor.
    Measures model loading latency.
    """
    print(f"[*] Loading SAM 2.1 model...")
    print(f"    Config:     {config_path}")
    print(f"    Checkpoint: {checkpoint_path}")
    print(f"    Device:     {device}")

    t0 = time.perf_counter()
    sam2_model = build_sam2(config_path, checkpoint_path, device=device)
    predictor = SAM2ImagePredictor(sam2_model)
    load_time = time.perf_counter() - t0

    print(f"[+] Model loaded successfully in {load_time:.3f} s")
    return predictor, load_time


def create_overlay(
    image_np: np.ndarray,
    mask_np: np.ndarray,
    output_path: str,
    points: Optional[np.ndarray] = None,
    point_labels: Optional[np.ndarray] = None,
    box: Optional[np.ndarray] = None,
    title: str = "SAM 2.1 Segmentation Overlay"
):
    """
    Create and save visual overlay showing:
    - Original RGB image
    - Translucent colored segmentation mask
    - Point markers (green star for foreground, red cross for background)
    - Bounding box outline
    """
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    ax.imshow(image_np)

    # Semi-transparent mask overlay (cyan/emerald color)
    mask_color = np.array([30 / 255.0, 144 / 255.0, 255 / 255.0, 0.5])  # Dodger Blue with alpha 0.5
    h, w = mask_np.shape[-2:]
    colored_mask = mask_np.reshape(h, w, 1) * mask_color.reshape(1, 1, -1)
    ax.imshow(colored_mask)

    # Plot point prompts if provided
    if points is not None and point_labels is not None:
        pos_points = points[point_labels == 1]
        neg_points = points[point_labels == 0]

        if len(pos_points) > 0:
            ax.scatter(
                pos_points[:, 0], pos_points[:, 1],
                color="lime", marker="*", s=250, edgecolor="black", linewidth=1.5,
                label="Foreground Point (1)"
            )
        if len(neg_points) > 0:
            ax.scatter(
                neg_points[:, 0], neg_points[:, 1],
                color="red", marker="X", s=200, edgecolor="black", linewidth=1.5,
                label="Background Point (0)"
            )

    # Plot bounding box if provided
    if box is not None:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        rect = patches.Rectangle(
            (x0, y0), bw, bh,
            linewidth=2.5, edgecolor="yellow", facecolor="none",
            linestyle="--", label="Bounding Box Prompt"
        )
        ax.add_patch(rect)

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.axis("off")
    ax.legend(loc="upper right", framealpha=0.85, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"[+] Saved visual overlay to: {output_path}")


def log_results_csv(csv_path: str, row_dict: dict):
    """
    Record execution metadata to results CSV.
    """
    fieldnames = [
        "pipeline_name",
        "image_name",
        "image_dimensions",
        "model_checkpoint",
        "prompt_type",
        "model_load_time_s",
        "inference_time_s",
        "dice_score",
        "iou_score",
        "cpu_ram_notes",
        "errors_notes"
    ]
    file_exists = os.path.exists(csv_path)
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)
    print(f"[+] Execution metrics appended to: {csv_path}")


def main():
    args = parse_args()

    # Determine paths relative to this script
    script_dir = Path(__file__).resolve().parent
    exp_dir = script_dir.parent

    # Checkpoint path
    checkpoint_path = args.checkpoint or str(exp_dir / "checkpoints" / "sam2.1_hiera_tiny.pt")
    if not os.path.exists(checkpoint_path):
        print(f"[!] Error: Checkpoint not found at: {checkpoint_path}", file=sys.stderr)
        sys.exit(1)

    # Image path
    if args.image:
        image_path = Path(args.image)
    else:
        # Default: search data/ directory
        data_dir = script_dir / "data"
        candidates = list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.png")) + list(data_dir.glob("*.jpeg"))
        if not candidates:
            print(f"[!] Error: No image found in {data_dir}", file=sys.stderr)
            sys.exit(1)
        image_path = candidates[0]

    if not image_path.exists():
        print(f"[!] Error: Input image does not exist: {image_path}", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else script_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv_path = str(output_dir / "results.csv")

    # Load and inspect image
    print(f"\n[*] Processing image: {image_path.name}")
    pil_img = Image.open(image_path).convert("RGB")
    width, height = pil_img.size
    image_np = np.array(pil_img)
    dimensions_str = f"{width}x{height} (RGB)"
    print(f"    Image dimensions: {dimensions_str}")

    # Dual hardware device support: auto-detects CUDA on company GPU servers, falls back to CPU on laptop
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"    Execution device: {device}")

    # Load Model
    predictor, load_time = load_model(args.config, checkpoint_path, device=device)

    # Set image into predictor (measures embedding extraction latency)
    t_emb_start = time.perf_counter()
    with torch.inference_mode():
        predictor.set_image(image_np)
    embedding_time = time.perf_counter() - t_emb_start
    print(f"[+] Image embeddings computed in: {embedding_time:.3f} s")

    # Define prompts
    # 1. Point prompts
    if args.points and args.point_labels:
        pt_list = [[float(v) for v in p.split(",")] for p in args.points.split(";")]
        input_points = np.array(pt_list, dtype=np.float32)
        lbl_list = [int(v) for v in args.point_labels.split(",")]
        input_labels = np.array(lbl_list, dtype=np.int32)
    else:
        # Default centered foreground point prompt
        cx, cy = width / 2.0, height / 2.0
        input_points = np.array([[cx, cy]], dtype=np.float32)
        input_labels = np.array([1], dtype=np.int32)

    # 2. Box prompts
    if args.box:
        box_coords = [float(v) for v in args.box.split(",")]
        input_box = np.array(box_coords, dtype=np.float32)
    else:
        # Default box covering central 50% region
        x0 = width * 0.25
        y0 = height * 0.25
        x1 = width * 0.75
        y1 = height * 0.75
        input_box = np.array([x0, y0, x1, y1], dtype=np.float32)

    prompt_runs = []
    if args.prompt_type in ["point", "both"]:
        prompt_runs.append({
            "type": "point",
            "points": input_points,
            "labels": input_labels,
            "box": None,
            "desc": f"{len(input_points)} point prompt(s)"
        })
    if args.prompt_type in ["box", "both"]:
        prompt_runs.append({
            "type": "box",
            "points": None,
            "labels": None,
            "box": input_box,
            "desc": f"Box prompt [{input_box[0]:.0f}, {input_box[1]:.0f}, {input_box[2]:.0f}, {input_box[3]:.0f}]"
        })

    # Execute Inference Runs
    stem = image_path.stem
    for run in prompt_runs:
        ptype = run["type"]
        pts = run["points"]
        lbls = run["labels"]
        bx = run["box"]

        print(f"\n[*] Running inference with prompt: {run['desc']}")
        t_inf_start = time.perf_counter()
        with torch.inference_mode():
            masks, scores, logits = predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                box=bx,
                multimask_output=True
            )
        inference_time = time.perf_counter() - t_inf_start
        print(f"[+] Prediction finished in {inference_time:.3f} s")
        print(f"    Returned {len(masks)} candidate masks. Scores: {[round(float(s), 4) for s in scores]}")

        # Select highest-scoring mask
        best_idx = int(np.argmax(scores))
        best_mask = masks[best_idx].astype(np.uint8)
        best_score = float(scores[best_idx])
        print(f"    Selected best mask (index {best_idx}, score {best_score:.4f})")

        # Save binary mask as .npy and .png
        mask_png_name = f"{stem}_{ptype}_mask.png"
        mask_npy_name = f"{stem}_{ptype}_mask.npy"
        mask_png_path = output_dir / mask_png_name
        mask_npy_path = output_dir / mask_npy_name

        # Save numpy array
        np.save(mask_npy_path, best_mask)

        # Save binary PNG (0 and 255)
        mask_img = Image.fromarray(best_mask * 255)
        mask_img.save(mask_png_path)
        print(f"[+] Saved binary mask: {mask_png_path}")

        # Save Visual Overlay
        overlay_name = f"{stem}_{ptype}_overlay.png"
        overlay_path = str(output_dir / overlay_name)
        create_overlay(
            image_np=image_np,
            mask_np=best_mask,
            output_path=overlay_path,
            points=pts,
            point_labels=lbls,
            box=bx,
            title=f"SAM 2.1 — {image_path.name} ({ptype.capitalize()} Prompt, Confidence: {best_score:.2%})"
        )

        # Append to CSV
        log_results_csv(
            results_csv_path,
            {
                "pipeline_name": "general-2d",
                "image_name": image_path.name,
                "image_dimensions": dimensions_str,
                "model_checkpoint": Path(checkpoint_path).name,
                "prompt_type": ptype,
                "model_load_time_s": f"{load_time:.4f}",
                "inference_time_s": f"{inference_time:.4f}",
                "dice_score": "NA",  # Ground-truth mask not available for general 2D natural photos
                "iou_score": "NA",
                "cpu_ram_notes": f"CPU Mode (Embedding: {embedding_time:.3f}s)",
                "errors_notes": f"Best mask index {best_idx}, confidence score: {best_score:.4f}"
            }
        )

    print(f"\n[✓] General 2D pipeline completed successfully!")
    print(f"    Outputs available in: {output_dir}")


if __name__ == "__main__":
    main()

