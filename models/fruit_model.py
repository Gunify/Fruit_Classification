from pathlib import Path
import keras
from config import FRUIT_MODEL_PATH, FRUIT_CLASSES

def load_fruit_model(model_path: Path = FRUIT_MODEL_PATH):
    """Load the trained fruit-type classifier."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Fruit model not found at {model_path}. "
            "Train it first using training/train_fruit_model.py."
        )
    return keras.models.load_model(model_path)

def predict_fruit(image_batch, model):
    """Return the highest-probability fruit class and its confidence."""
    probabilities = model.predict(image_batch, verbose=0)[0]
    index = int(probabilities.argmax())
    return {"class": FRUIT_CLASSES[index], "confidence": float(probabilities[index])}
