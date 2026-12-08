
import numpy as np

from config import CONDITION_CONFIDENCE_THRESHOLD


def classify_freshness(image_batch, model, class_names):
    predictions = model.predict(image_batch, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    condition = class_names[predicted_index]
    confidence = float(predictions[predicted_index])

    valid = confidence >= CONDITION_CONFIDENCE_THRESHOLD

    return {
        "success": valid,
        "condition": condition if valid else "unknown",
        "confidence": confidence,
        "probabilities": {
            name: float(probability)
            for name, probability in zip(class_names, predictions)
        }
    }
