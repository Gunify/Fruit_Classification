from models.freshness_model import predict_freshness
from config import FRESHNESS_CONFIDENCE_THRESHOLD, FRESHNESS_CLASSES

def classify_freshness(image_batch, model):
    prediction = predict_freshness(image_batch, model)
    condition = prediction["class"]
    confidence = prediction["confidence"]
    valid = condition in FRESHNESS_CLASSES and confidence >= FRESHNESS_CONFIDENCE_THRESHOLD
    return {
        "success": valid,
        "condition": condition if valid else "unknown",
        "confidence": confidence
    }
