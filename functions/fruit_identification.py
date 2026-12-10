
import numpy as np
from PIL import Image

from config import FRUIT_CLASSES, FRUIT_CONFIDENCE_THRESHOLD


def detect_fruits(image, detector, confidence_threshold=0.20):
    """Return every detected fruit with its original-image box and padded crop."""
    pixels = np.asarray(image.convert("RGB")).copy()
    results = detector.predict(pixels, conf=confidence_threshold, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return []

    boxes = results[0].boxes
    confidences = boxes.conf.cpu().numpy()
    coordinates = boxes.xyxy.cpu().numpy().round().astype(int)
    width, height = image.size
    source = Image.fromarray(pixels)
    detections = []
    for (x1, y1, x2, y2), confidence in zip(coordinates, confidences):
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        pad_x = int((x2 - x1) * 0.08)
        pad_y = int((y2 - y1) * 0.08)
        crop_bounds = (
            max(0, x1 - pad_x), max(0, y1 - pad_y),
            min(width, x2 + pad_x), min(height, y2 + pad_y),
        )
        detections.append({
            "box": (x1, y1, x2, y2),
            "crop": source.crop(crop_bounds),
            "detector_confidence": float(confidence),
        })

    return sorted(
        detections,
        key=lambda detection: detection["detector_confidence"],
        reverse=True,
    )


def detect_primary_fruit(image, detector, confidence_threshold=0.20):
    """Compatibility helper that returns the highest-confidence fruit crop."""
    detections = detect_fruits(image, detector, confidence_threshold)
    return detections[0]["crop"] if detections else None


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
