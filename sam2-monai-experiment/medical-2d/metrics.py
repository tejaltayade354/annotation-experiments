from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sam2_monai.medical import calculate_metrics

__all__ = ["calculate_metrics"]
