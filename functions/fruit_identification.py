
import numpy as np
from PIL import Image

from config import FRUIT_CLASSES, FRUIT_CONFIDENCE_THRESHOLD


def detect_primary_fruit(image, detector, confidence_threshold=0.20):
    """Return the most confident detected fruit crop, or None when absent."""
    pixels = np.asarray(image.convert("RGB")).copy()
    results = detector.predict(pixels, conf=confidence_threshold, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes
    index = int(np.argmax(boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = boxes.xyxy[index].cpu().numpy().round().astype(int)
    width, height = image.size
    pad_x = int((x2 - x1) * 0.08)
    pad_y = int((y2 - y1) * 0.08)
    bounds = (
        max(0, x1 - pad_x), max(0, y1 - pad_y),
        min(width, x2 + pad_x), min(height, y2 + pad_y),
    )
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    return Image.fromarray(pixels).crop(bounds)


def identify_fruit(image_batch, model):
    predictions = model.predict(image_batch, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    fruit = FRUIT_CLASSES[predicted_index]
    confidence = float(predictions[predicted_index])

    valid = confidence >= FRUIT_CONFIDENCE_THRESHOLD

    return {
        "success": valid,
        "fruit": fruit if valid else "unknown",
        "confidence": confidence,
        "probabilities": {
            name: float(probability)
            for name, probability in zip(FRUIT_CLASSES, predictions)
        }
    }
