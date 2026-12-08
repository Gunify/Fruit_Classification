from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"

FRUIT_MODEL_PATH = WEIGHTS_DIR / "fruit_model.keras"
FRESHNESS_MODEL_PATH = WEIGHTS_DIR / "freshness_model.keras"

FRUIT_CLASSES = ["avocado", "orange", "watermelon"]
FRESHNESS_CLASSES = ["fresh", "overripe", "rotten"]

IMAGE_SIZE = (224, 224)
FRUIT_CONFIDENCE_THRESHOLD = 0.70
FRESHNESS_CONFIDENCE_THRESHOLD = 0.75
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
