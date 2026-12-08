from models.fruit_model import predict_fruit
from config import FRUIT_CONFIDENCE_THRESHOLD, FRUIT_CLASSES

def identify_fruit(image_batch, model):
    prediction = predict_fruit(image_batch, model)
    fruit = prediction["class"]
    confidence = prediction["confidence"]
    valid = fruit in FRUIT_CLASSES and confidence >= FRUIT_CONFIDENCE_THRESHOLD
    return {
        "success": valid,
        "fruit": fruit if valid else "unknown",
        "confidence": confidence
    }
