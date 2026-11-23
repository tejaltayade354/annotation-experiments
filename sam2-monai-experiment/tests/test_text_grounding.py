import unittest
from unittest.mock import patch

import numpy as np
import torch

from sam2_monai import text_grounding
from sam2_monai.inference import segment_boxes


class FakeInputs(dict):
    def __init__(self):
        super().__init__(pixel_values=torch.zeros((1, 3, 4, 4)))
        self.input_ids = torch.ones((1, 4), dtype=torch.int64)

    def to(self, device):
        return self


class FakeProcessor:
    def __init__(self):
        self.prompt = None
        self.postprocess_args = None

    def __call__(self, images, text, return_tensors):
        self.prompt = text
        return FakeInputs()

    def post_process_grounded_object_detection(self, outputs, input_ids, **kwargs):
        self.postprocess_args = kwargs
        return [{
            "boxes": torch.tensor([[2.0, 3.0, 18.0, 22.0]]),
            "scores": torch.tensor([0.87]),
            "text_labels": ["red apple"],
        }]


class FakeModel:
    def __call__(self, **inputs):
        return object()


class FakePredictor:
    def __init__(self):
        self.set_image_calls = 0
        self.boxes = []

    def set_image(self, image):
        self.set_image_calls += 1

    def predict(self, box, multimask_output):
        self.boxes.append(box.tolist())
        mask = np.zeros((1, 4, 5), dtype=bool)
        mask[0, 1:3, len(self.boxes) - 1:len(self.boxes) + 1] = True
        return mask, np.array([0.8]), None


class TextGroundingTests(unittest.TestCase):
    def test_text_prompt_returns_grounded_boxes_and_labels(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        processor = FakeProcessor()
        with patch.object(
            text_grounding,
            "_get_detector",
            return_value=(processor, FakeModel(), "cpu"),
        ):
            detections = text_grounding.detect_objects(image, "  red apple  ", threshold=0.4)

        self.assertEqual(processor.prompt, "red apple.")
        self.assertEqual(processor.postprocess_args["target_sizes"], [(24, 32)])
        self.assertEqual(processor.postprocess_args["threshold"], 0.4)
        self.assertEqual(
            detections,
            [{"box": [2.0, 3.0, 18.0, 22.0], "score": 0.8700000047683716, "label": "red apple"}],
        )

    def test_sam_segments_each_box_and_combines_masks(self):
        predictor = FakePredictor()
        image = np.zeros((4, 5, 3), dtype=np.uint8)
        boxes = [[0.0, 0.0, 2.0, 3.0], [2.0, 0.0, 5.0, 3.0]]

        mask, scores = segment_boxes(predictor, image, boxes)

        self.assertEqual(predictor.set_image_calls, 1)
        self.assertEqual(predictor.boxes, boxes)
        self.assertEqual(scores, [0.8, 0.8])
        self.assertEqual(int(mask.sum()), 6)


if __name__ == "__main__":
    unittest.main()
