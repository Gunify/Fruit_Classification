from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
from config import IMAGE_SIZE, SUPPORTED_FORMATS

def load_image(image_path):
    """Open an image safely and convert it to RGB. Return None if unreadable."""
    path = Path(image_path)
    if path.suffix.lower() not in SUPPORTED_FORMATS or not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None

def validate_image(image):
    """Basic validation for a loaded PIL image."""
    return isinstance(image, Image.Image) and image.width > 0 and image.height > 0

def preprocess_image(image):
    """Resize and scale pixels to [0, 1]; return a batch for Keras."""
    if not validate_image(image):
        raise ValueError("Expected a valid PIL image.")
    resized = image.resize(IMAGE_SIZE)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)
