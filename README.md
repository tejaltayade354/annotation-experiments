# AI Object Detection & Image Segmentation Experiments

> 🚀 **Quick Start for New Team Members**: See the complete step-by-step terminal execution guide and folder flow here:  
> 👉 [**EXPERIMENTS_MASTER_GUIDE.md**](EXPERIMENTS_MASTER_GUIDE.md)

This repository contains practical AI-assisted image annotation and segmentation experiments using pretrained models (**RT-DETR**, **YOLO11**, and **SAM 2**) along with a desktop correction tool, a **Label Studio** ML backend integration, and a **MONAI** medical 2D segmentation pipeline.

---

## Project Structure

```
annotation-experiments/
│
├── images/                             # Input images for detection experiments
│   ├── test_image.jpg                  # Standard test image
│   ├── simple_image.jpg                # Minimalist test image
│   └── ...
│
├── outputs/                            # Generated detection outputs & corrections
│   ├── annotated_test_image.jpg        # Visual detection from Exp 1
│   ├── detections_test_image.json      # Structured JSON from Exp 1
│   ├── original_ai_predictions.json    # Baseline AI predictions from Exp 2
│   ├── corrected_annotations.json      # Manually corrected annotations from Exp 2
│   └── corrected_annotated_image.jpg   # Corrected visual image from Exp 2
│
├── label-studio-experiment/            # Label Studio ML Backend & Annotation integration
│   ├── yolo-integration/               # Pretrained YOLO11 FastAPI ML backend
│   │   ├── server.py                   # FastAPI ML backend server (runs on port 9090)
│   │   ├── model.py                    # LabelStudioMLBase model class with YOLO11n inference
│   │   ├── push_predictions.py         # Utility script to push YOLO predictions to Label Studio API
│   │   ├── test_backend.py             # Integration verification test suite
│   │   ├── config.json                 # Backend configuration settings
│   │   ├── yolo11n.pt                  # Pretrained YOLO11n weights (5.4 MB)
│   │   ├── requirements.txt            # ML backend dependencies (FastAPI, Uvicorn, Ultralytics)
│   │   ├── _wsgi.py                    # Optional Flask/WSGI entrypoint fallback
│   │   └── README.md                   # Complete Label Studio setup & execution guide
│   ├── exports/                        # Exported annotations (JSON) from Label Studio
│   └── images/                         # Dataset images used inside Label Studio
│
├── sam2-monai-experiment/              # SAM 2 & MONAI 2D Image Segmentation Experiments
│   ├── checkpoints/                    # Local storage for official SAM 2 checkpoints (*.pt)
│   ├── docs/
│   │   └── LICENSES.md                 # Documented licenses, citations, and official download sources
│   ├── general-2d/                     # Pipeline 1: Natural 2D Image Segmentation (SAM 2)
│   │   ├── data/                       # Sample natural 2D test images
│   │   └── outputs/                    # Segmentation masks, visual overlays, latency logs
│   ├── medical-2d/                     # Pipeline 2: Medical 2D Image Segmentation (MONAI + SAM 2)
│   │   ├── data/                       # 2D medical images, extracted slices, and GT masks
│   │   └── outputs/                    # Predicted masks, overlays, Dice & IoU reports
│   ├── .gitignore                      # Excludes large checkpoint files (*.pt, *.pth), venvs, caches
│   ├── requirements.txt                # Dedicated package dependencies
│   └── README.md                       # Comprehensive setup and execution documentation
│
├── rtdetr_experiment.py                # Experiment 1: Automated Detection (RT-DETR)
├── human_in_the_loop_correction.py     # Experiment 2: Human-in-the-Loop Desktop Tool (Tkinter)
├── rtdetr-l.pt                         # Pretrained RT-DETR model weights
├── yolo11n.pt                          # Pretrained YOLO11n model weights
├── requirements.txt                    # Project root dependencies
└── README.md                           # Documentation & execution guide
```

---

## Setup & Installation

### Option A: Using the Python Virtual Environment (Recommended)

Open PowerShell in the project directory:

```powershell
# 1. Activate the existing virtual environment
venv\Scripts\Activate.ps1

# 2. Ensure dependencies are installed
pip install -r requirements.txt
```

_(No additional packages are needed for Experiment 2, as it uses Python's built-in Tkinter and Pillow)._

---

## Experiment 1: Pretrained RT-DETR Detection

Automated zero-shot object detection on images without training or fine-tuning.

### Run Experiment 1:

```powershell
# Run with default image (images/test_image.jpg):
python rtdetr_experiment.py

# Or run with any specific image:
python rtdetr_experiment.py images/simple_image.jpg
```

### What It Does:

1. Loads `rtdetr-l.pt` (automatically cached or downloaded by Ultralytics).
2. Performs zero-shot inference.
3. Prints detected objects, class names, confidence scores, and bounding boxes to the console.
4. Saves visual output to `outputs/annotated_<image_name>.jpg`.
5. Exports detection metadata to `outputs/detections_<image_name>.json`.

---

## Experiment 2: Human-in-the-Loop Bounding Box Correction

An interactive desktop application where AI predictions serve as starting proposals, and a human annotator can refine, correct, and curate annotations.

### Run Experiment 2:

```powershell
# Run with default image (images/test_image.jpg):
python human_in_the_loop_correction.py

# Or run on any custom image:
python human_in_the_loop_correction.py images/simple_image.jpg
```

### Features & Capabilities:

- **Baseline Caching**: Immediately saves original AI predictions separately to `outputs/original_ai_predictions.json`.
- **Interactive Move**: Click on any box to select it; drag from inside to move.
- **Interactive Resize**: Drag any of the 4 corner handles (`NW`, `NE`, `SW`, `SE`) to resize.
- **Delete Boxes**: Select any unwanted box and press `Delete` / `Backspace` or click `Delete Box`.
- **Relabel**: Select a box, modify its label in the right sidebar, and click `Apply Label`.
- **Draw New Boxes**: Switch to `Draw New Box (D)` mode, click and drag on the image to create a box, and enter its class name.
- **Save Corrections**: Click `Save Corrections` (or press `Ctrl+S`) to write:
  - `outputs/corrected_annotations.json` (includes status: `ai_predicted`, `modified`, or `added`).
  - `outputs/corrected_annotated_image.jpg` (visual corrected image).

### Keyboard Shortcuts:

| Key                    | Action                                 |
| ---------------------- | -------------------------------------- |
| `S`                    | Switch to Select / Move / Resize mode  |
| `D`                    | Switch to Draw New Box mode            |
| `Delete` / `Backspace` | Delete currently selected bounding box |
| `Escape`               | Deselect all bounding boxes            |
| `Ctrl + S`             | Save corrected annotations             |

---

## JSON Output Comparison

### Original AI Predictions (`outputs/original_ai_predictions.json`):

```json
{
  "source_image": "test_image.jpg",
  "model": "rtdetr-l.pt",
  "total_predictions": 45,
  "predictions": [
    {
      "id": 1,
      "class_name": "car",
      "confidence": 0.9438,
      "bbox_xyxy": [266.97, 571.48, 462.29, 730.51]
    }
  ]
}
```

### Corrected Annotations (`outputs/corrected_annotations.json`):

```json
{
  "source_image": "test_image.jpg",
  "model_baseline": "rtdetr-l.pt",
  "total_corrected_annotations": 42,
  "annotations": [
    {
      "id": 1,
      "class_name": "taxi",
      "confidence": 0.9438,
      "status": "modified",
      "bbox_xyxy": [265.0, 570.0, 465.5, 732.0]
    }
  ]
}
```

---

## Experiment 3: Label Studio YOLO11 ML Backend

A local **FastAPI** + **Uvicorn** machine learning backend that connects directly to **Label Studio** to generate zero-shot bounding box pre-annotations using pretrained **YOLO11n**.

### Key Highlights:
- **FastAPI ML Server**: Exposes `/health`, `/setup`, and `/predict` endpoints conforming to Label Studio ML Backend SDK specs.
- **Dynamic Label Mapping**: Automatically matches Label Studio UI tags to YOLO COCO classes (e.g., `Dog`, `Car`, `Person`, `Bicycle`, `Airplane`, `Apple`, etc.).
- **Percentage Coordinate Conversion**: Automatically normalizes bounding boxes from pixel coordinates to Label Studio percentage coordinates (`0%` - `100%`).
- **Direct API Push Script**: Includes [`push_predictions.py`](file:///label-studio-experiment/yolo-integration/push_predictions.py) to batch-infer and sync predictions directly into Label Studio tasks via REST API.

For detailed instructions on configuring and running the backend with Label Studio, see:
👉 [**Label Studio YOLO Integration Guide**](file:///label-studio-experiment/yolo-integration/README.md)

---

## Experiment 4: SAM 2 & MONAI 2D Image Segmentation

Two independent 2D segmentation pipelines leveraging Meta's official **SAM 2** (Segment Anything Model 2) and **MONAI** for medical domain imaging.

### Key Highlights:
- **Pipeline 1 (General 2D Images)**: Zero-shot promptable segmentation on natural RGB images using `SAM2ImagePredictor` with point and bounding-box prompts, exporting binary masks, visual overlays, and latency logs.
- **Pipeline 2 (Medical 2D Images)**: Integrates **MONAI** for medical image loading, intensity normalization (CT Hounsfield windowing, MRI percentile scaling), and 2D slice preparation, paired with **SAM 2** zero-shot segmentation and quantitative validation (Dice Score & IoU).
- **Interactive React UI**: Segment individual images or batch-process a folder of images using text prompts; click foreground/background points or draw boxes to refine segmentation. Masks, overlays, result metadata and dataset manifests are automatically saved. Medical mode supports NIfTI slice selection, MONAI intensity windows and optional ground-truth evaluation.
- **Text Prompting (General Images)**: Describe an object or category (e.g. `red apple` or `fruits`); Grounding DINO proposes object boxes and SAM 2 generates the corresponding masks. This is general-image functionality and may miss or misidentify objects.
- **Environment & Acceleration**: Runs on Python `3.10.8` in **CPU mode** (no active NVIDIA GPU), utilizing official lightweight checkpoints (`sam2.1_hiera_tiny.pt` / `sam2.1_hiera_small.pt`).

For detailed documentation, architecture, and setup instructions, see:
👉 [**SAM 2 & MONAI Experiment Guide**](sam2-monai-experiment/README.md)
