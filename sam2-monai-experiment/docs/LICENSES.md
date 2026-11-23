# License & Attribution Documentation

This document records the exact sources, licenses, and terms of use for all code, model checkpoints, dependencies, and datasets planned for the `sam2-monai-experiment` project.

---

## 1. SAM 2 (Segment Anything Model 2)

- **Organization**: Meta AI Research (FAIR)
- **Repository**: [https://github.com/facebookresearch/sam2](https://github.com/facebookresearch/sam2)
- **Code License**: **Apache License 2.0**
- **Model Checkpoints**:
  - `sam2.1_hiera_tiny.pt` (~156 MB) - Fastest, lowest memory footprint (ideal for CPU/Edge verification)
  - `sam2.1_hiera_small.pt` (~185 MB)
  - `sam2.1_hiera_base_plus.pt` (~323 MB)
  - `sam2.1_hiera_large.pt` (~898 MB)
- **Checkpoint License**: **Apache License 2.0**
- **Official Download Source**:
  - Direct Meta AWS CDN: `https://dl.fbaipublicfiles.com/segment_anything_2/092824/<checkpoint_name>.pt`
  - Hugging Face Mirror: `https://huggingface.co/facebook/sam2.1-hiera-tiny`
- **Citation**:
  > Ravi, N., Gabeur, V., Hu, Y. T., Hu, R., Ryali, C., Ma, T., Khedr, H., Rädle, R., Rolland, C., Gustafson, L., Mintun, E., Pan, J., Alwala, K. V., Carion, N., Wu, C. Y., Girshick, R., Dollár, P., & Feichtenhofer, C. (2024). *SAM 2: Segment Anything in Images and Videos*. arXiv:2408.00714.

---

## 2. MONAI (Medical Open Network for AI)

- **Organization**: Project MONAI (supported by NVIDIA, King's College London, et al.)
- **Repository**: [https://github.com/Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI)
- **License**: **Apache License 2.0**
- **Purpose**: Medical image I/O, intensity normalization (e.g., MinMax, Percentile, Z-score, Hounsfield Unit windowing), spatial reslicing (converting 3D volumetric slices to 2D), and tensor transformations while strictly preserving medical metadata and radiometry.
- **Citation**:
  > MONAI Consortium. (2020). *MONAI: Medical Open Network for AI*. Zenodo.

---

## 3. Core Software Dependencies

| Dependency | License | Source / Repository | Purpose |
| :--- | :--- | :--- | :--- |
| **PyTorch** | Modified BSD | [pytorch.org](https://pytorch.org/) | Deep learning tensor framework & runtime |
| **torchvision** | BSD 3-Clause | [github.com/pytorch/vision](https://github.com/pytorch/vision) | Image transformations and tensor utilities |
| **MONAI** | Apache 2.0 | [github.com/Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) | Medical image loading and transformation |
| **NumPy** | BSD 3-Clause | [numpy.org](https://numpy.org/) | Numerical array manipulation and metrics |
| **Pillow (PIL)** | HPND | [python-pillow.org](https://python-pillow.org/) | 2D image reading and visual mask overlays |
| **Matplotlib** | PSF / BSD | [matplotlib.org](https://matplotlib.org/) | Visualization of segmentation overlays and prompts |
| **NiBabel** *(optional)* | MIT | [nipy.org/nibabel](https://nipy.org/nibabel/) | NIfTI (`.nii` / `.nii.gz`) volumetric medical slice parsing |
| **SimpleITK** *(optional)* | Apache 2.0 | [simpleitk.org](https://simpleitk.org/) | Medical image I/O format support (DICOM, NRRD, MHA) |

---

## 4. Datasets & Sample Imagery

- **General 2D Images**:
  - Source: Open-access datasets / public domain test photos (CC0 or CC-BY licensed images, e.g., Unsplash, Pexels, or standard test photos).
- **Medical 2D Images & Slices**:
  - Source: Standard open-access medical benchmarks (e.g., MedMNIST under CC-BY 4.0, ISIC dermoscopy dataset under CC-BY / CC0, or open CT/MRI slices with corresponding ground-truth segmentation masks).
  - Usage restriction: Used strictly for zero-shot testing and evaluation of segmentation metrics (Dice / IoU).

---

## 5. Compliance Checklist

- [x] No training or fine-tuning of SAM 2 weights is conducted.
- [x] Checkpoint licenses and official sources explicitly verified (Apache 2.0).
- [x] Dedicated dependencies isolated from root project requirements.
- [x] Checkpoint binaries excluded from version control via `.gitignore`.

