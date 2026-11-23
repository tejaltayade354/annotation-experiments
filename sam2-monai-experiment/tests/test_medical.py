import io
import unittest

import nibabel as nib
import numpy as np
from PIL import Image

from sam2_monai.medical import (
    calculate_metrics,
    normalize_medical_slice,
    prepare_ground_truth,
    prepare_medical_image,
)


class MedicalProcessingTests(unittest.TestCase):
    def test_metrics_cover_identical_and_empty_masks(self):
        identical = np.array([[True, False], [True, False]])
        self.assertEqual(calculate_metrics(identical, identical), {"dice": 1.0, "iou": 1.0})
        self.assertEqual(
            calculate_metrics(np.zeros((2, 2)), np.zeros((2, 2))),
            {"dice": 1.0, "iou": 1.0},
        )

    def test_ct_window_normalization_clips_to_uint8(self):
        normalized = normalize_medical_slice(
            np.array([[-2000, -160, 240, 2000]], dtype=np.float32),
            "ct-soft-tissue",
        )
        np.testing.assert_array_equal(normalized, [[0, 0, 255, 255]])
        self.assertEqual(normalized.dtype, np.uint8)

    def test_medical_raster_becomes_three_channel_rgb(self):
        buffer = io.BytesIO()
        Image.fromarray(np.array([[0, 20], [40, 60]], dtype=np.uint8)).save(buffer, format="PNG")

        image, metadata = prepare_medical_image(
            buffer.getvalue(),
            "scan.png",
            window="percentile",
        )

        self.assertEqual(image.shape, (2, 2, 3))
        self.assertEqual(metadata["slice_count"], 1)
        np.testing.assert_array_equal(image[:, :, 0], image[:, :, 1])

    def test_nifti_slice_is_canonical_axial_and_ground_truth_accepts_2d_mask(self):
        volume = np.arange(3 * 4 * 2, dtype=np.float32).reshape((3, 4, 2))
        nifti_bytes = nib.Nifti1Image(volume, np.eye(4)).to_bytes()
        image, metadata = prepare_medical_image(
            nifti_bytes,
            "volume.nii",
            slice_index=1,
            window="percentile",
        )
        self.assertEqual(image.shape, (4, 3, 3))
        self.assertEqual(metadata["slice_index"], 1)

        mask_buffer = io.BytesIO()
        Image.fromarray(np.array([[0, 1, 0], [1, 1, 0], [0, 0, 0], [0, 1, 0]], dtype=np.uint8)).save(
            mask_buffer,
            format="PNG",
        )
        mask = prepare_ground_truth(
            mask_buffer.getvalue(),
            "slice-mask.png",
            slice_index=1,
            expected_shape=(4, 3),
        )
        self.assertEqual(mask.shape, (4, 3))
        self.assertEqual(int(mask.sum()), 4)


if __name__ == "__main__":
    unittest.main()
