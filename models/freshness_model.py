from pathlib import Path
import keras
from config import FRESHNESS_MODEL_PATH, FRESHNESS_CLASSES

def load_freshness_model(model_path: Path = FRESHNESS_MODEL_PATH):
    """Load the shared freshness classifier (trained on all three fruit types)."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Freshness model not found at {model_path}. "
            "Train it first using training/train_freshness_model.py."
        )
    return keras.models.load_model(model_path)

def predict_freshness(image_batch, model):
    """Return the highest-probability freshness class and its confidence."""
    probabilities = model.predict(image_batch, verbose=0)[0]
    index = int(probabilities.argmax())
    return {
        "class": FRESHNESS_CLASSES[index],
        "confidence": float(probabilities[index])
    }
