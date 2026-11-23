import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend import storage


class OutputStorageTests(unittest.TestCase):
    def test_single_image_results_are_saved_in_an_isolated_folder(self):
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        mask = np.zeros((8, 10), dtype=np.uint8)
        mask[2:5, 3:7] = 1

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(storage, "OUTPUT_ROOT", Path(temporary_directory)):
                context = storage.create_output_context("session-id", "scan one.png", None, None, 1)
                saved_to = storage.save_segmentation(
                    image,
                    mask,
                    context,
                    {"method": "text", "prompt": "apple", "score": 0.9},
                )
                output_directory = Path(temporary_directory) / saved_to
                self.assertTrue((output_directory / "mask.png").is_file())
                self.assertTrue((output_directory / "overlay.png").is_file())
                result = json.loads((output_directory / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(result["prompt"], "apple")
                self.assertEqual(np.asarray(Image.open(output_directory / "mask.png")).sum(), int(mask.sum() * 255))

    def test_dataset_manifest_tracks_uploads_and_segmentation_outputs(self):
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        mask = np.ones((8, 10), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(storage, "OUTPUT_ROOT", Path(temporary_directory)):
                context = storage.create_output_context(
                    "session-id",
                    "apple.png",
                    "dataset-id",
                    "fruit dataset",
                    1,
                    "fruit dataset/red/apple.png",
                )
                manifest_relative_path = storage.register_dataset_item(context, {"width": 10, "height": 8})
                storage.save_segmentation(
                    image,
                    mask,
                    context,
                    {"method": "text", "prompt": "apple", "score": 0.95},
                )
                manifest_path = Path(temporary_directory) / manifest_relative_path
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                item = manifest["items"][0]
                self.assertEqual(item["status"], "segmented")
                self.assertEqual(item["filename"], "fruit dataset/red/apple.png")
                self.assertTrue((Path(temporary_directory) / item["outputs"]["mask"]).is_file())


if __name__ == "__main__":
    unittest.main()
