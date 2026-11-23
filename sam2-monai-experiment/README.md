# SAM 2 & MONAI 2D Image Segmentation Experiments

This folder contains two independent, zero-shot 2D image segmentation experiments leveraging Meta's official **SAM 2** (Segment Anything Model 2) alongside the **MONAI** framework for medical domain images.

---

## System & Environment Specifications

| Component | Specification | Notes |
| :--- | :--- | :--- |
| **Python Version** | `3.10.8` (64-bit AMD64) | Tested on Windows 10/11 (`10.0.26200-SP0`) |
| **GPU / Acceleration** | No NVIDIA GPU detected (`nvidia-smi` not found) | System operates in **CPU mode** (`torch.cuda.is_available() == False`) |
| **Recommended Checkpoint** | `sam2.1_hiera_tiny.pt` (~156 MB) or `sam2.1_hiera_small.pt` (~185 MB) | Optimized for CPU inference speed, responsiveness, and low RAM overhead |
| **Frameworks** | Meta SAM 2 (`SAM2ImagePredictor`) & MONAI | Separate pipelines; no model training or fine-tuning |

---

## Architecture Overview

```
                                      ┌────────────────────────────────────────────────────────┐
                                      │                      SAM 2                             │
                                      │  (Official Checkpoint: sam2.1_hiera_tiny.pt / small)   │
                                      │             SAM2ImagePredictor (Zero-Shot)             │
                                      └──────────────────────────┬─────────────────────────────┘
                                                                 │
                                ┌────────────────────────────────┴────────────────────────────────┐
                                │                                                                 │
                                ▼                                                                 ▼
                 ┌─────────────────────────────┐                                   ┌─────────────────────────────┐
                 │       General 2D Images     │                                   │       Medical 2D Images     │
                 │   (Natural RGB Photos/Docs) │                                   │    (CT/MRI Slices, X-rays)  │
                 └──────────────┬──────────────┘                                   └──────────────┬──────────────┘
                                │                                                                 │
                                │ Standard PIL/NumPy                                              │ MONAI Transforms
                                │ RGB Loading (H, W, 3)                                           │ (ScaleIntensityRange,
                                │                                                                 │  EnsureChannelFirst,
                                │                                                                 │  2D Slice Extraction,
                                │                                                                 │  Intensity Normalization)
                                ▼                                                                 ▼
                 ┌─────────────────────────────┐                                   ┌─────────────────────────────┐
                 │       Prompts Input         │                                   │       Prompts Input         │
                 │   - Point Prompts           │                                   │   - Point Prompts           │
                 │   - Bounding Box Prompts    │                                   │   - Bounding Box Prompts    │
                 └──────────────┬──────────────┘                                   └──────────────┬──────────────┘
                                │                                                                 │
                                ▼                                                                 ▼
                 ┌─────────────────────────────┐                                   ┌─────────────────────────────┐
                 │          Outputs            │                                   │          Outputs            │
                 │   - Binary Masks (.png/.npy)│                                   │   - Binary Masks (.png/.npy)│
                 │   - Visual Overlays         │                                   │   - Visual Overlays         │
                 │   - Latency / Timing Log    │                                   │   - Metrics: Dice & IoU     │
                 │                             │                                   │     (vs Ground-Truth Mask)  │
                 └─────────────────────────────┘                                   └─────────────────────────────┘
```

---

## Directory Structure

```
sam2-monai-experiment/
│
├── general-2d/                     # Pipeline 1: Natural 2D Image Segmentation
│   ├── data/                       # Sample 2D natural images
│   ├── outputs/                    # Segmentation masks, visual overlays, latency metrics
│   └── run_general_sam2.py         # General 2D runner with point & box prompts
│
├── medical-2d/                     # Pipeline 2: Medical 2D Image & Slice Segmentation
│   ├── data/                       # 2D medical images, extracted slices, and ground-truth masks
│   ├── outputs/                    # Predicted masks, overlays, Dice and IoU evaluation logs
│   ├── preprocessing.py            # MONAI intensity normalization helpers
│   ├── metrics.py                  # Dice score and IoU evaluation utilities
│   └── run_medical_sam2.py         # Medical 2D/NIfTI runner with point & box prompts
│
├── backend/                        # Local FastAPI service used by the React UI
├── sam2_monai/                     # Shared SAM 2, MONAI, and Grounding DINO inference
├── web/                            # React + Vite interactive segmentation interface
├── checkpoints/                    # Local storage for official SAM 2 checkpoints (git-ignored)
├── docs/                           # Documentation and license attributions
│   └── LICENSES.md                 # Detailed licenses for code, weights, dependencies, and datasets
│
├── .gitignore                      # Excludes large checkpoint files (*.pt, *.pth), venvs, caches
├── requirements.txt                # Dedicated package dependencies
└── README.md                       # Comprehensive setup and execution documentation
```

---

## Setup & Implementation Plan

### Step 1: Environment Setup (WSL2 + Ubuntu-22.04)

#### WSL Filesystem Performance Architecture
When working with WSL2, cross-filesystem I/O (i.e. accessing Windows `/mnt/c/` from WSL2) incurs a 10–30x performance penalty for small-file metadata operations like Python package installations. To optimize installation speed and prevent stalled builds:
- The isolated Python virtual environment is located in the native WSL2 Linux ext4 filesystem at `~/sam2_venv`.
- Experiment code, datasets, and output artifacts remain located directly in the Windows workspace at `/mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment/`.
- Commands are executed via WSL2 referencing the native interpreter: `~/sam2_venv/bin/python3`.

#### Setup Commands Executed
```bash
# 1. Create native WSL2 virtual environment in Ubuntu-22.04
python3 -m venv --without-pip ~/sam2_venv

# 2. Bootstrap pip
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
~/sam2_venv/bin/python3 /tmp/get-pip.py

# 3. Install PyTorch CPU & torchvision
~/sam2_venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install Meta SAM 2 (CPU mode, without CUDA extension compilation)
SAM2_BUILD_CUDA=0 ~/sam2_venv/bin/pip install --no-build-isolation git+https://github.com/facebookresearch/sam2.git

# 5. Install MONAI and scientific imaging dependencies
~/sam2_venv/bin/pip install monai nibabel scipy scikit-image matplotlib
```

#### Verified Installed Versions & Runtime Status
| Package / Property | Installed Version / Status | Notes |
| :--- | :--- | :--- |
| **OS / Environment** | Ubuntu 22.04.5 LTS (WSL2) | Linux 6.6.x kernel |
| **Python** | `3.10.12` | GCC 11.4.0 64-bit |
| **PyTorch** | `2.14.1+cpu` | Official CPU build |
| **Torchvision** | `0.29.2+cpu` | Official CPU build |
| **torch.cuda.is_available()** | `False` | Confirmed CPU-only mode |
| **CUDA Device Count** | `0` | No GPU attached |
| **SAM 2** | `SAM-2==1.0` (commit `2b90b9f`) | Meta official repository |
| **MONAI** | `1.6.1` | Medical imaging framework |
| **Nibabel** | `5.4.2` | Medical file format I/O |
| **SciPy** | `1.15.3` | Scientific computing |
| **Scikit-image** | `0.25.2` | Image processing |
| **Matplotlib** | `3.10.9` | Visualization & overlays |
| **Pillow** | `12.3.0` | Image handling |

#### Verification Test Command
```bash
~/sam2_venv/bin/python3 -c "
import torch, torchvision, monai, sam2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
print('CUDA Available:', torch.cuda.is_available())
print('SAM 2 & MONAI imports OK')
"
```

### Step 2: Checkpoint Acquisition
The official Meta SAM 2.1 Tiny checkpoint is stored in `checkpoints/sam2.1_hiera_tiny.pt` (~149 MB).
```bash
cd checkpoints
curl -L -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```
*Licence evidence & commercial-use status documented in [`docs/LICENSES.md`](docs/LICENSES.md).*

### Step 3: Pipeline 1 — General 2D Segmentation
The script `general-2d/run_general_sam2.py` implements zero-shot 2D segmentation with point and bounding box prompts:

#### Execution Command
```bash
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 general-2d/run_general_sam2.py"
```

#### CLI Options
* `--image`: Path to input image (defaults to first image in `general-2d/data/`)
* `--prompt-type`: `point`, `box`, or `both` (default: `both`)
* `--points`: Point coordinates e.g. `'250,200;100,50'`
* `--point-labels`: Point labels e.g. `'1,0'` (1=foreground, 0=background)
* `--box`: Bounding box coordinates e.g. `'x_min,y_min,x_max,y_max'`

#### Benchmark Results (CPU Execution)
| Image | Dimensions | Checkpoint | Prompt Type | Model Load Time | Inference Time | Confidence Score | Outputs Generated |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `simple_image.jpg` | 1200x896 | `sam2.1_hiera_tiny.pt` | Point Prompt | 6.88 s | **0.109 s** | 97.77% | Mask (`.png`, `.npy`), Overlay (`.png`) |
| `simple_image.jpg` | 1200x896 | `sam2.1_hiera_tiny.pt` | Box Prompt | 6.88 s | **0.156 s** | 86.23% | Mask (`.png`, `.npy`), Overlay (`.png`) |
| `test_image.jpg` | 1200x896 | `sam2.1_hiera_tiny.pt` | Point Prompt | 5.50 s | **0.113 s** | 42.13% | Mask (`.png`, `.npy`), Overlay (`.png`) |
| `test_image.jpg` | 1200x896 | `sam2.1_hiera_tiny.pt` | Box Prompt | 5.50 s | **0.229 s** | 15.17% | Mask (`.png`, `.npy`), Overlay (`.png`) |

All benchmark metrics are logged to [`general-2d/outputs/results.csv`](general-2d/outputs/results.csv).

### Step 4: Pipeline 2 — Medical 2D Segmentation with MONAI Preprocessing

#### Model Selection: Why Meta SAM 2.1 + MONAI (and Why NOT MedSAM)?
* **Model Used:** Official **Meta SAM 2.1** (`sam2.1_hiera_tiny.pt`, ~149 MB) with **MONAI 1.6.1**.
* **Why NOT MedSAM?**
  1. **Older Architecture:** MedSAM is based on the legacy SAM-1 ViT-B architecture (2023, ~380 MB), which is computationally heavy on CPU and lacks the hierarchical attention, streaming memory, and speed of SAM 2.1 (Hiera architecture, 2024).
  2. **Zero-Shot Decoupling:** MedSAM was statically fine-tuned on specific public medical datasets. Our experiment explores true **Foundation Model Zero-Shot Generalization**: using **MONAI** as the clinical radiometry engine (intensity windowing, clipping, resampling) and **SAM 2.1** as the promptable segmentation engine. This decouples medical radiometry from model weights, allowing zero-shot adaptation across diverse modalities without requiring expensive medical re-training.
  3. **Strict Compliance:** Project requirements strictly mandated the official Meta SAM 2 implementation without fine-tuning or modifying base checkpoints.

#### Medical Modalities Supported
1. **2D Medical Scans:** Grayscale PNG, JPEG, TIFF (e.g. Chest X-rays, Ultrasound, 2D MRI slices).
2. **Volumetric NIfTI Scans (`.nii`, `.nii.gz`):** 3D CT/MRI volumes where individual axial slices are extracted and preprocessed via NiBabel and MONAI.

#### MONAI Intensity Windowing
Medical images feature wide dynamic ranges (e.g. Hounsfield Units from -1000 to +1000 in CT). MONAI transforms normalize them for SAM 2:
* `--window percentile`: Auto 1st–99th percentile normalization (ideal for Brain MRI, Ultrasound, Grayscale X-ray).
* `--window ct-soft-tissue`: Clips Hounsfield Units to `[-160, +240] HU` (ideal for abdominal organs, liver, kidneys, muscles).
* `--window ct-lung`: Clips Hounsfield Units to `[-1000, +400] HU` (ideal for lung parenchyma, pulmonary nodules, airways).

#### Execution Commands (Step-by-Step)

##### Test 1: Brain MRI Tumor Segmentation (Box Prompt + Ground Truth Evaluation)
```bash
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/brain_mri_slice.png --box '145,90,185,130' --ground-truth medical-2d/data/brain_mri_tumor_gt.png"
```

##### Test 2: Chest CT Lung Nodule Segmentation (CT Lung Window)
```bash
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/chest_ct_slice.png --box '70,105,100,135' --window ct-lung --ground-truth medical-2d/data/chest_ct_nodule_gt.png"
```

##### Test 3: 3D NIfTI Volume Axial Slice Extraction (Slice Index 8)
```bash
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/brain_mri_volume.nii.gz --slice-index 8 --box '145,90,185,130' --ground-truth medical-2d/data/brain_mri_tumor_gt.nii.gz"
```

#### Benchmark Results (CPU Execution)
| Modality & Image | Slice | MONAI Window | Prompt Type | Confidence Score | Dice Score (DSC) | IoU Score | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brain MRI** (`brain_mri_slice.png`) | 0 | `percentile` | Point Prompt (`165,110`) | 77.47% | **0.5266** | 0.3574 | 3.31 s |
| **Brain MRI** (`brain_mri_slice.png`) | 0 | `percentile` | Box Prompt (`145,90,185,130`) | **95.25%** | **0.9879 (98.8%)** | **0.9762 (97.6%)** | **2.72 s** |
| **Chest CT** (`chest_ct_slice.png`) | 0 | `ct-lung` | Box Prompt (`70,105,100,135`) | **95.23%** | **0.9545 (95.5%)** | **0.9130 (91.3%)** | **2.99 s** |
| **3D NIfTI** (`brain_mri_volume.nii.gz`) | 8 | `percentile` | Box Prompt (`145,90,185,130`) | **95.25%** | **0.9879 (98.8%)** | **0.9762 (97.6%)** | **2.81 s** |

*All results automatically logged to [`medical-2d/outputs/results.csv`](medical-2d/outputs/results.csv).*

---

## Interactive React UI — Complete Usage Guide

The local React app provides a full visual annotation studio with AI-powered point/box prompts
and manual freehand Brush & Eraser tools for both General images and MONAI medical imaging.

---

### Part A: Starting the Servers (Every Session)

#### Step 1 — Kill Any Stale Processes (Run First If Getting Port Errors)

If you see errors like `Address already in use` or `Port 5173/5174 is in use`:

**In WSL2 — kills stale uvicorn/Python server on port 8000:**
```powershell
wsl.exe -d Ubuntu-22.04 -e bash -c "pkill -9 -f uvicorn; pkill -9 -f python3; sleep 1; echo Killed"
```

**In Windows PowerShell — kills stale Vite/Node server on ports 5173-5175:**
```powershell
npx kill-port 5173 5174 5175
```

Wait 3 seconds for ports to release, then proceed.

---

#### Step 2 — Start Backend API Server (Terminal 1 — WSL2)

Open a **new PowerShell terminal** and run:

```powershell
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"
```

Expected output:
```
INFO:     Started server process [xxxx]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

**Leave this terminal running — do NOT close it.**

---

#### Step 3 — Start Frontend UI (Terminal 2 — Windows PowerShell)

Open a **second new PowerShell terminal** and run:

```powershell
cd C:\Users\Tejal\CDAC\annotation-experiments\sam2-monai-experiment\web
npm run dev
```

Expected output:
```
VITE v6.4.6  ready in 1200 ms
  Local:   http://localhost:5173/
```

Open `http://localhost:5173` in your browser.
(If 5173 is busy, Vite automatically tries 5174 → 5175. Use whatever URL it shows.)

> **Status indicator:** Top-right corner mein green dot + `SAM 2 ready · CPU` dikhega jab dono servers chal rahe hon.

---

### Part B: UI Par Kaise Segment Karein — Step-by-Step

#### Mode 1: General 2D Image Segmentation

1. **Tab Select Karen:** Page ke top pe `◈ General image` tab click karein.
2. **Image Upload Karen:**
   - `Single image` → Browse se koi bhi `.png`, `.jpg`, `.tiff` file select karein.
   - `Image dataset` → Poore folder ke images ek saath batch process karne ke liye select karein (max 500).
   - `Load image` button dabayein.
3. **Tool aur Prompt Select Karen:**

   | Tool | Kab Use Karein | Kaise Use Karein |
   |:---|:---|:---|
   | **+ Point** | Specific object click karna ho | Canvas par object ke center pe click karein. `Include (+)` foreground ke liye, `Exclude (-)` background ke liye. |
   | **Box** | Object ke around rectangle banana ho | Canvas par click-and-drag karke bounding box draw karein. |
   | **Brush** | Hath se mask paint karna ho | Slider se brush size set karein, mouse se directly image par paint karein. |
   | **Eraser** | Existing mask se kuch area hatana ho | Slider se size set karein, mouse se painted area par draw karein to erase. |

4. **AI Mask Generate Karen (Point/Box tools ke liye):**
   - Points ya box add karne ke baad `Generate AI mask` button dabayein.
   - 2-4 seconds mein SAM 2 segment generate karega (CPU par ~2-3s).
   - Canvas par blue overlay dikhega + right panel mein `Model Score`, `Latency` show hoga.

5. **Text Prompt (General mode only):**
   - `Describe what to segment` box mein English mein object ka naam likhein, e.g., `lung`, `car`, `apple`.
   - `Find & segment` dabayein. Grounding DINO object dhundhega, SAM 2 mask banayega.

6. **Mask Download Karen:** `↓ Download mask` button se binary PNG mask download karein.

---

#### Mode 2: Medical 2D Image Segmentation (MONAI)

1. **Tab Select Karen:** `Medical image MONAI` tab click karein.
2. **Medical Image Upload Karen:**
   - **2D scans:** `.png`, `.jpg`, `.tiff` Chest X-ray, Brain MRI slice, COVID X-ray.
   - **3D Volumes:** `.nii`, `.nii.gz` NIfTI CT/MRI volumes.
   - `Load image` button dabayein.
3. **MONAI Window Setting Select Karen** (image load karne se pehle):

   | MONAI Window | Kab Use Karein |
   |:---|:---|
   | `MRI / auto percentile` | Brain MRI, X-ray, Ultrasound (default) |
   | `CT · soft tissue` | Liver, Kidney, Muscles, Abdominal organs |
   | `CT · lung` | Lungs, Pulmonary nodules, Airways |

4. **NIfTI Volumes ke liye `Axial slice` Index Dein:**
   - `.nii.gz` file load karne par `Axial slice` input field dikhega.
   - Jis slice ko dekhna hai uska index enter karein (e.g., `8`).

5. **Prompt Add Karen:**
   - `Box` tool select karein → target anatomy/lesion ke around box draw karein.
   - Ya `Point` tool se target area par click karein.
   - `Generate AI mask` dabayein → SAM 2 mask + Dice/IoU ready.

6. **Manual Brush se Refine Karen:**
   - `Brush` tool select karein.
   - `Copy AI mask to brush` dabayein — SAM 2 ka mask brush canvas par copy ho jayega.
   - Brush se missed areas paint karein ya Eraser se extra areas miten.
   - `Save manual mask` dabayein — edited mask save ho jayega.

7. **Ground Truth Upload karke Dice/IoU Evaluate Karen:**
   - Left panel ke `Evaluate (optional)` section mein `Ground-truth mask` select karein.
   - Matching binary mask PNG ya NIfTI select karke `Load ground truth` dabayein.
   - System automatically **Dice Similarity Coefficient (DSC)** aur **IoU Score** live calculate karega.

---

#### Mode 3: AI Mask + Manual Brush Hybrid Annotation Workflow

Yeh sabse powerful workflow hai clinical annotation ke liye:

```
Step 1: Image load karein (Medical ya General mode)
         ↓
Step 2: Box ya Point se "Generate AI mask" (SAM 2 ~98% accuracy)
         ↓
Step 3: Brush tool select karein
         ↓
Step 4: "Copy AI mask to brush" button dabayein
         ↓ (AI mask brush canvas par load ho jayega)
Step 5: Eraser se boundary trim karein / Brush se missed parts paint karein
         ↓
Step 6: "Save manual mask" — final edited mask save + re-evaluated
         ↓
Step 7: "Download mask" se PNG export karein
```

---

### Part C: Output Files Kahan Save Hote Hain?

```
sam2-monai-experiment/
├── general-2d/outputs/
│   ├── single/[image_name]/
│   │   ├── mask.png          <- Binary mask (0 & 255)
│   │   ├── mask.npy          <- NumPy array (0 & 1)
│   │   ├── overlay.png       <- Image + Blue mask overlay
│   │   └── result.json       <- Prompt coords, score, metadata
│   ├── datasets/[name]_[id]/ <- Batch dataset runs
│   └── results.csv           <- Latency audit log
│
└── medical-2d/outputs/
    ├── single/[scan_name]/
    │   ├── mask.png
    │   ├── mask.npy
    │   ├── overlay.png
    │   └── result.json       <- Includes Dice & IoU scores
    ├── datasets/[name]_[id]/
    └── results.csv           <- Medical validation log (Dice/IoU)
```

> Every segmentation (AI prompt-based ya Manual Brush-based) auto-saves to the correct folder.

---

### Part D: Testing with COVID-19 X-Ray Dataset (Kaggle)

A sample from the COVID-19 Radiography Database is already copied to the project:

```
medical-2d/data/covid19_xray/images/COVID-1.png   <- Chest X-ray (299x299)
medical-2d/data/covid19_xray/masks/COVID-1.png    <- Lung ground-truth mask
```

**UI Test Steps:**
1. `Medical image MONAI` tab select karein.
2. `COVID-1.png` upload karein (images folder se).
3. MONAI Window: `MRI / auto percentile` select karein.
4. `Box` tool se lungs ke around box draw karein (roughly full image area).
5. `Generate AI mask` dabayein.
6. Ground truth section mein `masks/COVID-1.png` upload karein.
7. `Load ground truth` dabayein → Live Dice/IoU score display hoga.

**CLI equivalent (WSL2):**
```powershell
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/covid19_xray/images/COVID-1.png --box '30,40,260,250' --ground-truth medical-2d/data/covid19_xray/masks/COVID-1.png"
```

---

### Medical CLI Reference

```bash
# Brain MRI Tumor Segmentation
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/brain_mri_slice.png --box '145,90,185,130' --ground-truth medical-2d/data/brain_mri_tumor_gt.png"

# Chest CT Lung Nodule
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/chest_ct_slice.png --box '70,105,100,135' --window ct-lung --ground-truth medical-2d/data/chest_ct_nodule_gt.png"

# 3D NIfTI Volume (Slice 8)
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py --image medical-2d/data/brain_mri_volume.nii.gz --slice-index 8 --box '145,90,185,130' --ground-truth medical-2d/data/brain_mri_tumor_gt.nii.gz"
```

**Medical-use limitation:** This is a promptable 2D research/demo pipeline, not a clinical diagnostic tool.
SAM 2 masks must be reviewed by a qualified professional. Do not use for diagnosis or treatment decisions.
