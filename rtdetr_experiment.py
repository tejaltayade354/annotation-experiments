"""
RT-DETR Object Detection Experiment
===================================
A beginner-friendly script for AI-assisted image annotation using a pretrained
Real-Time DEtection TRansformer (RT-DETR-L) model via Ultralytics.

Key Steps:
1. Load pretrained RT-DETR model ('rtdetr-l.pt').
2. Read an image from the 'images/' folder.
3. Perform inference (object detection without training or fine-tuning).
4. Print detected object classes and confidence scores to console.
5. Save the annotated image with bounding boxes into 'outputs/'.
6. Export detection data (classes, confidence, coordinates) as JSON into 'outputs/'.
"""

import sys
import json
from pathlib import Path
from ultralytics import RTDETR


def run_rtdetr_experiment(
    image_path: str = "images/test_image.jpg",
    model_name: str = "rtdetr-l.pt",
    output_dir: str = "outputs",
    confidence_threshold: float = 0.35,
):
    """Run pretrained RT-DETR object detection on a test image.

    Args:
        image_path: Path to the input image file.
        model_name: Pretrained weights name or file (default: 'rtdetr-l.pt').
        output_dir: Directory where outputs will be saved.
        confidence_threshold: Minimum confidence score (0.0 to 1.0) to filter detections.
    """
    print("=" * 60)
    print("      RT-DETR AI-Assisted Image Annotation Experiment      ")
    print("=" * 60)

    # -------------------------------------------------------------
    # Step 1: Validate input image exists (Error Handling)
    # -------------------------------------------------------------
    input_file = Path(image_path)
    if not input_file.exists():
        print(f"\n[ERROR] Input image not found: {input_file.resolve()}")
        print(f"Please ensure an image is placed at '{image_path}'.")
        sys.exit(1)

    print(f"\n[1/5] Input image found: {input_file}")

    # Ensure output directory exists
    output_folder = Path(output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # Step 2: Load pretrained RT-DETR model (Error Handling)
    # -------------------------------------------------------------
    print(f"[2/5] Loading pretrained model: '{model_name}'...")
    try:
        # Ultralytics will automatically download 'rtdetr-l.pt' if not already cached
        model = RTDETR(model_name)
        print("[+] Model loaded successfully!")
    except Exception as e:
        print(f"\n[ERROR] Failed to load RT-DETR model '{model_name}': {e}")
        print("Please check your internet connection (for first-time model download) or weights path.")
        sys.exit(1)

    # -------------------------------------------------------------
    # Step 3: Perform Object Detection Inference
    # -------------------------------------------------------------
    print(f"[3/5] Running inference (confidence threshold: {confidence_threshold})...")
    try:
        # Run inference directly on the image without training/fine-tuning
        results = model.predict(
            source=str(input_file),
            conf=confidence_threshold,
            save=False,  # We handle saving explicitly below
            verbose=False,
        )
    except Exception as e:
        print(f"\n[ERROR] Error occurred during model prediction: {e}")
        sys.exit(1)

    # Results object for the first (and only) image
    result = results[0]
    boxes = result.boxes
    names = result.names  # Mapping from class ID to class name
    total_detections = len(boxes)

    print(f"[+] Detection complete. Found {total_detections} object(s).")

    # -------------------------------------------------------------
    # Step 4: Display Detections & Prepare Structured Data
    # -------------------------------------------------------------
    print("\n[4/5] Detection Results:")
    print("-" * 60)
    print(f"{'#':<4} {'Class Name':<18} {'Confidence':<12} {'Bounding Box [x1, y1, x2, y2]'}")
    print("-" * 60)

    detections_list = []
    for idx in range(total_detections):
        cls_id = int(boxes.cls[idx].item())
        conf = float(boxes.conf[idx].item())
        # Bounding box in [x1, y1, x2, y2] format (top-left and bottom-right corners)
        xyxy = [round(float(coord), 2) for coord in boxes.xyxy[idx].tolist()]
        class_name = names.get(cls_id, f"class_{cls_id}")

        # Display detection to console
        print(f"{idx + 1:<4} {class_name:<18} {conf * 100:>6.2f}%     {xyxy}")

        # Store in list for JSON export
        detections_list.append({
            "detection_id": idx + 1,
            "class_id": cls_id,
            "class_name": class_name,
            "confidence": round(conf, 4),
            "bbox_xyxy": xyxy,
        })

    if total_detections == 0:
        print("No objects detected above the confidence threshold.")

    # -------------------------------------------------------------
    # Step 5: Save Annotated Image and JSON Results
    # -------------------------------------------------------------
    print("\n[5/5] Saving outputs...")

    # 1. Save annotated image with bounding boxes & labels
    annotated_image_path = output_folder / f"annotated_{input_file.name}"
    result.save(filename=str(annotated_image_path))
    print(f"[+] Saved annotated image -> {annotated_image_path}")

    # 2. Save detection results to JSON format
    json_path = output_folder / f"detections_{input_file.stem}.json"
    detection_summary = {
        "model": model_name,
        "input_image": str(input_file.name),
        "confidence_threshold": confidence_threshold,
        "total_detections": total_detections,
        "detections": detections_list,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detection_summary, f, indent=4)
    print(f"[+] Saved detection JSON   -> {json_path}")

    print("\n" + "=" * 60)
    print("Experiment completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    # Default parameters: easily modified or passed via argument (e.g., python rtdetr_experiment.py images/simple_image.jpg)
    default_image = "images/simple_image.jpg" if Path("images/simple_image.jpg").exists() else "images/test_image.jpg"
    IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else default_image
    MODEL_NAME = "rtdetr-l.pt"
    OUTPUT_DIR = "outputs"
    CONF_THRESHOLD = 0.35

    run_rtdetr_experiment(
        image_path=IMAGE_PATH,
        model_name=MODEL_NAME,
        output_dir=OUTPUT_DIR,
        confidence_threshold=CONF_THRESHOLD,
    )
