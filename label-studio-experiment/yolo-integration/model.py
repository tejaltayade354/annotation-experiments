import os
import tempfile
import logging
import requests
from typing import List, Dict, Optional
from PIL import Image
from ultralytics import YOLO

from label_studio_ml.model import LabelStudioMLBase
from label_studio_tools.core.label_config import parse_config

logger = logging.getLogger(__name__)


class YOLO11Model(LabelStudioMLBase):
    """
    Label Studio ML Backend integrating pretrained Ultralytics YOLO11n.
    Performs zero-shot inference for object detection without retraining.
    """

    def __init__(
        self,
        label_config: Optional[str] = None,
        model_path: str = "yolo11n.pt",
        score_threshold: float = 0.25,
        **kwargs,
    ):
        """
        Initialize the YOLO11 Label Studio ML model backend.

        :param label_config: Label Studio XML configuration string
        :param model_path: Path to pretrained YOLO weights (defaults to 'yolo11n.pt')
        :param score_threshold: Minimum confidence score to filter bounding boxes
        """
        super().__init__(label_config=label_config, **kwargs)

        self.model_version = "yolo11n"
        self.score_threshold = float(score_threshold)

        # Resolve model weights path
        if not os.path.isabs(model_path):
            current_dir = os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(current_dir, model_path)
            if os.path.exists(candidate):
                model_path = candidate
            elif os.path.exists(os.path.join(os.getcwd(), model_path)):
                model_path = os.path.join(os.getcwd(), model_path)

        logger.info(f"Loading pretrained YOLO weights from: {model_path}")
        self.model = YOLO(model_path)

        # Default Label Studio tag names matching project configuration
        self.from_name = "label"
        self.to_name = "image"
        self.value = "image"

        # target_classes will be built dynamically from label_config
        # Maps YOLO class name (lowercase) -> Label Studio label (exact case)
        self.target_classes = {}

        if self.label_config:
            self._parse_label_config()

    def _parse_label_config(self):
        """
        Parses Label Studio XML configuration to automatically extract
        control tags, object tags, and project label names.
        Dynamically maps ALL configured labels to YOLO COCO classes (case-insensitive).
        """
        try:
            parsed = parse_config(self.label_config)
            for tag_name, tag_info in parsed.items():
                if tag_info.get("type") == "RectangleLabels":
                    self.from_name = tag_name
                    to_names = tag_info.get("to_name", [])
                    if to_names:
                        self.to_name = to_names[0]
                    inputs = tag_info.get("inputs", [])
                    if inputs:
                        self.value = inputs[0].get("value", "image")

                    # Get all YOLO class names (lowercase)
                    yolo_classes = {name.lower(): name for name in self.model.names.values()}

                    # Dynamically match every Label Studio label to a YOLO COCO class
                    configured_labels = tag_info.get("labels", [])
                    self.target_classes = {}
                    for label in configured_labels:
                        label_lower = label.lower()
                        if label_lower in yolo_classes:
                            # Direct match: e.g. "Dog" -> "dog" in YOLO
                            self.target_classes[label_lower] = label
                        else:
                            # Partial match: e.g. "Green Bean" won't match but try anyway
                            for yolo_name_lower in yolo_classes:
                                if yolo_name_lower in label_lower or label_lower in yolo_name_lower:
                                    self.target_classes[yolo_name_lower] = label
                                    break

                    if not self.target_classes:
                        logger.warning(
                            "No Label Studio labels matched YOLO COCO classes! "
                            f"Labels: {configured_labels} | YOLO classes: {list(yolo_classes.keys())}"
                        )
                    break

            logger.info(
                f"Configured from_name='{self.from_name}', to_name='{self.to_name}', "
                f"value='{self.value}', target_classes={self.target_classes}"
            )
        except Exception as e:
            logger.warning(f"Could not parse label_config: {e}. Using default settings.")

    def _resolve_image_path(self, image_url: str, task_id: Optional[int] = None) -> str:
        """
        Resolves an incoming task image URL into a valid local file path.
        Handles:
          - Direct absolute file paths
          - Local dataset folders (offline testing)
          - Label Studio /data/upload/... URLs (downloads via HTTP)
          - Remote http/https URLs (downloads to temp file)
        """
        # Case 1: Direct file path that already exists on disk
        if os.path.isfile(image_url):
            return os.path.abspath(image_url)

        # Case 2: Local dataset folders check
        basename = os.path.basename(image_url)
        stripped_name = basename.split("-", 1)[-1] if "-" in basename else basename

        current_dir = os.path.dirname(os.path.abspath(__file__))
        search_dirs = [
            os.path.abspath(os.path.join(current_dir, "..", "images")),
            os.path.abspath(os.path.join(current_dir, "..", "..", "images")),
            os.path.abspath("images"),
            os.path.abspath("label-studio-experiment/images"),
        ]

        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for candidate_name in [basename, stripped_name]:
                candidate = os.path.join(d, candidate_name)
                if os.path.isfile(candidate):
                    return candidate

        # Case 3: Label Studio /data/upload/... or /data/local-files/...
        # Download the image directly from Label Studio server
        ls_url = os.environ.get("LABEL_STUDIO_URL", "http://localhost:8081")
        ls_api_key = os.environ.get("LABEL_STUDIO_API_KEY", "")

        if image_url.startswith("/data/") or image_url.startswith("data/"):
            full_url = f"{ls_url.rstrip('/')}/{image_url.lstrip('/')}"
        elif image_url.startswith("http://") or image_url.startswith("https://"):
            full_url = image_url
        else:
            full_url = None

        if full_url:
            headers = {}
            if ls_api_key:
                headers["Authorization"] = f"Token {ls_api_key}"
            try:
                logger.info(f"Downloading image from Label Studio: {full_url}")
                response = requests.get(full_url, headers=headers, timeout=15)
                response.raise_for_status()
                suffix = os.path.splitext(basename)[-1] or ".jpg"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(response.content)
                tmp.flush()
                tmp.close()
                logger.info(f"Image downloaded to temp file: {tmp.name}")
                return tmp.name
            except Exception as e:
                logger.warning(f"HTTP download failed for {full_url}: {e}")

        # Case 4: Fall back to Label Studio SDK get_local_path
        try:
            return self.get_local_path(image_url, task_id=task_id)
        except Exception as e:
            raise FileNotFoundError(
                f"Unable to locate or download image '{image_url}' for task {task_id}: {e}"
            )

    def predict(self, tasks: List[Dict], **kwargs) -> List[Dict]:
        """
        Generate predictions for a batch of Label Studio tasks.

        :param tasks: List of Label Studio task dictionaries
        :return: List of prediction dictionaries in Label Studio ML Backend format
        """
        predictions = []

        for task in tasks:
            task_id = task.get("id")
            data = task.get("data", {})
            image_url = data.get(self.value) or data.get("image")

            if not image_url:
                logger.warning(f"Task {task_id} missing image key in 'data'. Skipping.")
                predictions.append({
                    "result": [],
                    "score": 0.0,
                    "model_version": self.model_version
                })
                continue

            try:
                local_image_path = self._resolve_image_path(image_url, task_id=task_id)
            except Exception as e:
                logger.error(f"Image resolution error for task {task_id}: {e}")
                predictions.append({
                    "result": [],
                    "score": 0.0,
                    "model_version": self.model_version
                })
                continue

            # Read image dimensions using Pillow
            with Image.open(local_image_path) as img:
                orig_width, orig_height = img.size

            # Run YOLO11 inference (pretrained weights, no training)
            inference_results = self.model.predict(
                local_image_path,
                conf=self.score_threshold,
                verbose=False
            )

            regions = []
            if inference_results and len(inference_results) > 0:
                boxes = inference_results[0].boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = self.model.names[cls_id].lower()
                    conf = float(box.conf[0])

                    # Filter: Only keep target classes (person, bicycle, car, dog)
                    if cls_name not in self.target_classes:
                        continue

                    label = self.target_classes[cls_name]
                    xyxy = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = xyxy

                    # Convert pixel coordinates to Label Studio percentage coordinates (0 - 100)
                    x_percent = max(0.0, min(100.0, (x1 / orig_width) * 100.0))
                    y_percent = max(0.0, min(100.0, (y1 / orig_height) * 100.0))
                    w_percent = max(0.0, min(100.0 - x_percent, ((x2 - x1) / orig_width) * 100.0))
                    h_percent = max(0.0, min(100.0 - y_percent, ((y2 - y1) / orig_height) * 100.0))

                    # Create region dict conforming to Label Studio format
                    regions.append({
                        "from_name": self.from_name,
                        "to_name": self.to_name,
                        "type": "rectanglelabels",
                        "original_width": orig_width,
                        "original_height": orig_height,
                        "image_rotation": 0,
                        "value": {
                            "rotation": 0,
                            "x": x_percent,
                            "y": y_percent,
                            "width": w_percent,
                            "height": h_percent,
                            "rectanglelabels": [label]
                        },
                        "score": conf
                    })

            # Calculate average confidence score for the task
            task_score = sum(r["score"] for r in regions) / len(regions) if regions else 1.0

            predictions.append({
                "result": regions,
                "score": task_score,
                "model_version": self.model_version
            })

        return predictions

    def fit(self, tasks, workdir=None, **kwargs):
        """
        No-op fit method. Training is disabled per requirement (pretrained inference only).
        """
        logger.info("Training is disabled. Pretrained weights are used for zero-shot inference.")
        return {}

