
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"

# Model paths
FRUIT_MODEL_PATH = WEIGHTS_DIR / "fruit_model.keras"
FRUIT_CROP_MODEL_PATH = WEIGHTS_DIR / "fruit_crop_model.keras"
FRUIT_DETECTOR_PATH = WEIGHTS_DIR / "fruit_detector.pt"

# Updated orange model
ORANGE_CONDITION_MODEL_PATH = WEIGHTS_DIR / "orange_ripeness_model.keras"

AVOCADO_CONDITION_MODEL_PATH = WEIGHTS_DIR / "avocado_condition_model.keras"
WATERMELON_CONDITION_MODEL_PATH = WEIGHTS_DIR / "watermelon_condition_model.keras"

# Exact class orders used during training
FRUIT_CLASSES = ["avocado", "orange", "watermelon"]

ORANGE_CONDITION_CLASSES = ["busuk", "matang", "tidak_matang"]
AVOCADO_CONDITION_CLASSES = ["busuk", "matang"]
WATERMELON_CONDITION_CLASSES = ["matang", "tidak_matang"]

# Image configuration
IMAGE_SIZE = (224, 224)

# Confidence thresholds
FRUIT_CONFIDENCE_THRESHOLD = 0.70
CONDITION_CONFIDENCE_THRESHOLD = 0.75

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
