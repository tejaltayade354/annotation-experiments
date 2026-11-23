#!/usr/bin/env python3
"""
Generate standardized 2D medical test images and ground-truth masks.

Creates:
1. Brain MRI slice (brain_mri_slice.png) + Tumor ground-truth mask (brain_mri_tumor_gt.png)
2. Chest CT slice with Hounsfield Units (chest_ct_slice.png) + Lung nodule ground-truth mask (chest_ct_nodule_gt.png)
3. 3D NIfTI sample volume (brain_mri_volume.nii.gz) + volume GT mask (brain_mri_tumor_gt.nii.gz)
"""

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import nibabel as nib


def generate_brain_mri():
    """Generate realistic 2D Brain MRI T1-weighted slice (256x256)."""
    h, w = 256, 256
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0

    # Base background (air: intensity ~ 5-10)
    img = np.random.normal(8, 2, (h, w)).astype(np.float32)

    # Skull boundary (ellipse)
    dist_skull = ((x - cx) / 88.0) ** 2 + ((y - cy) / 105.0) ** 2
    skull_mask = dist_skull <= 1.0
    img[skull_mask] = 160.0  # Skull bone / scalp

    # Brain parenchyma (ellipse slightly smaller)
    dist_brain = ((x - cx) / 80.0) ** 2 + ((y - cy) / 96.0) ** 2
    brain_mask = dist_brain <= 1.0

    # Gray matter base
    img[brain_mask] = 100.0 + np.random.normal(0, 5, np.sum(brain_mask))

    # White matter core
    dist_wm = ((x - cx) / 60.0) ** 2 + ((y - cy) / 72.0) ** 2
    wm_mask = dist_wm <= 1.0
    img[wm_mask] = 145.0 + np.random.normal(0, 4, np.sum(wm_mask))

    # Lateral Ventricles (CSF: dark, low T1 intensity ~ 25)
    v1 = (((x - (cx - 15)) / 10.0) ** 2 + ((y - cy) / 28.0) ** 2) <= 1.0
    v2 = (((x - (cx + 15)) / 10.0) ** 2 + ((y - cy) / 28.0) ** 2) <= 1.0
    ventricles = v1 | v2
    img[ventricles] = 30.0 + np.random.normal(0, 3, np.sum(ventricles))

    # Smooth anatomical boundaries
    img = gaussian_filter(img, sigma=1.2)

    # Tumor / Lesion (Hyperintense enhancing glioblastoma lesion in right hemisphere)
    # Centered at (x=165, y=110), radius ~ 18
    tumor_cx, tumor_cy = 165.0, 110.0
    dist_tumor = ((x - tumor_cx) / 18.0) ** 2 + ((y - tumor_cy) / 16.0) ** 2
    tumor_mask = (dist_tumor <= 1.0).astype(np.uint8)

    # Enhancing rim with necrotic core
    rim_mask = (dist_tumor <= 1.0) & (dist_tumor > 0.35)
    core_mask = dist_tumor <= 0.35

    img[rim_mask] = 235.0 + np.random.normal(0, 6, np.sum(rim_mask))
    img[core_mask] = 75.0 + np.random.normal(0, 5, np.sum(core_mask))

    # Clip to valid 8-bit range [0, 255]
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, tumor_mask


def generate_chest_ct():
    """Generate 2D Chest CT slice (256x256) with lung nodule."""
    h, w = 256, 256
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0

    # CT in Hounsfield Units: Air = -1000 HU
    ct = np.full((h, w), -1000.0, dtype=np.float32)

    # Thorax boundary
    dist_body = ((x - cx) / 105.0) ** 2 + ((y - cy) / 85.0) ** 2
    body_mask = dist_body <= 1.0
    ct[body_mask] = 40.0  # Soft tissue (+40 HU)

    # Ribs & Spine (Bone: +700 HU)
    dist_spine = ((x - cx) / 14.0) ** 2 + ((y - (cy + 60)) / 14.0) ** 2
    ct[dist_spine <= 1.0] = 750.0

    # Lungs (Air/Parenchyma: -650 HU)
    lung_left = (((x - (cx - 48)) / 35.0) ** 2 + ((y - (cy - 5)) / 55.0) ** 2) <= 1.0
    lung_right = (((x - (cx + 48)) / 35.0) ** 2 + ((y - (cy - 5)) / 55.0) ** 2) <= 1.0
    lungs = lung_left | lung_right
    ct[lungs] = -650.0 + np.random.normal(0, 25, np.sum(lungs))

    # Smooth anatomical transitions
    ct = gaussian_filter(ct, sigma=1.0)

    # Solitary Pulmonary Nodule (Dense soft-tissue mass ~ +20 HU inside left lung)
    # Centered at (x=85, y=120), radius ~ 12
    nodule_cx, nodule_cy = 85.0, 120.0
    dist_nodule = ((x - nodule_cx) / 12.0) ** 2 + ((y - nodule_cy) / 12.0) ** 2
    nodule_mask = (dist_nodule <= 1.0).astype(np.uint8)
    ct[dist_nodule <= 1.0] = 35.0 + np.random.normal(0, 8, np.sum(dist_nodule <= 1.0))

    return ct, nodule_mask


def generate_nifti_volume(slice_2d: np.ndarray, mask_2d: np.ndarray):
    """Stack 2D slice into a 3D NIfTI volume (256x256x16) for NIfTI slice testing."""
    depth = 16
    vol_img = np.zeros((*slice_2d.shape, depth), dtype=np.float32)
    vol_mask = np.zeros((*mask_2d.shape, depth), dtype=np.uint8)

    # Place the target slice at index 8 (middle axial slice)
    target_slice = 8
    for z in range(depth):
        scale = max(0.1, 1.0 - abs(z - target_slice) * 0.15)
        vol_img[:, :, z] = slice_2d * scale
        if z == target_slice:
            vol_mask[:, :, z] = mask_2d

    nii_img = nib.Nifti1Image(vol_img, affine=np.eye(4))
    nii_mask = nib.Nifti1Image(vol_mask, affine=np.eye(4))
    return nii_img, nii_mask


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[*] Generating standardized medical 2D test datasets...")

    # 1. Brain MRI 2D
    mri_img, mri_mask = generate_brain_mri()
    Image.fromarray(mri_img).save(data_dir / "brain_mri_slice.png")
    Image.fromarray(mri_mask * 255).save(data_dir / "brain_mri_tumor_gt.png")
    print(f"[+] Saved Brain MRI: {data_dir / 'brain_mri_slice.png'}")
    print(f"[+] Saved Brain MRI Tumor GT Mask: {data_dir / 'brain_mri_tumor_gt.png'}")

    # 2. Chest CT 2D (Float single channel)
    ct_img, ct_mask = generate_chest_ct()
    # Normalize CT for display preview PNG
    ct_preview = np.clip((ct_img - (-1000)) / (400 - (-1000)) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(ct_preview).save(data_dir / "chest_ct_slice.png")
    Image.fromarray(ct_mask * 255).save(data_dir / "chest_ct_nodule_gt.png")
    print(f"[+] Saved Chest CT: {data_dir / 'chest_ct_slice.png'}")
    print(f"[+] Saved Chest CT Nodule GT Mask: {data_dir / 'chest_ct_nodule_gt.png'}")

    # 3. NIfTI 3D Volume & Mask
    nii_img, nii_mask = generate_nifti_volume(mri_img.astype(np.float32), mri_mask)
    nib.save(nii_img, str(data_dir / "brain_mri_volume.nii.gz"))
    nib.save(nii_mask, str(data_dir / "brain_mri_tumor_gt.nii.gz"))
    print(f"[+] Saved 3D NIfTI Volume: {data_dir / 'brain_mri_volume.nii.gz'}")
    print(f"[+] Saved 3D NIfTI Mask: {data_dir / 'brain_mri_tumor_gt.nii.gz'}")

    print("\n[✓] All medical benchmark datasets created successfully in medical-2d/data/!")


if __name__ == "__main__":
    main()

