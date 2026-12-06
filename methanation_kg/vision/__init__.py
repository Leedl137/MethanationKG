"""Pipeline B: Legend-anchored computer-vision curve digitization."""
import os
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
os.environ.setdefault("YOLO_LEGEND_WEIGHTS", str(MODELS_DIR / "legend_stage1_yolov8n.pt"))
os.environ.setdefault("YOLO_LEGEND_CROP_WEIGHTS", str(MODELS_DIR / "legend_stage2_swatch_yolov8n.pt"))
os.environ.setdefault("LEGEND_VERIFIER_MODEL", str(MODELS_DIR / "verifier_v3_model.json"))
