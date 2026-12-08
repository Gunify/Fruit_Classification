
import numpy as np

from config import FRUIT_CLASSES, FRUIT_CONFIDENCE_THRESHOLD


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
