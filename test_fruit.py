import sys
from pathlib import Path

import numpy as np
import keras

from config import (
    FRUIT_MODEL_PATH,
    FRUIT_CLASSES,
    FRUIT_CONFIDENCE_THRESHOLD
)

from functions.image_processing import (
    load_image,
    preprocess_image
)


def predict_fruit(image_path):

    # Check image path
    image_path = Path(image_path)

    if not image_path.exists():
        print("ERROR: Image not found:", image_path)
        return

    # Load and preprocess image
    image = load_image(str(image_path))

    if image is None:
        print("ERROR: Could not load image.")
        return

    processed_image = preprocess_image(image)

    if processed_image is None:
        print("ERROR: Image preprocessing failed.")
        return

    # Load trained model
    model = keras.models.load_model(FRUIT_MODEL_PATH)

    # Make prediction
    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    fruit = FRUIT_CLASSES[predicted_index]
    confidence = float(predictions[predicted_index])

    # Display results
    print("\n========== FRUIT RECOGNITION ==========")

    print("Image:", image_path.name)
    print("Predicted fruit:", fruit)
    print(f"Confidence: {confidence:.2%}")

    print("\nAll predictions:")

    for index, class_name in enumerate(FRUIT_CLASSES):
        print(
            f"{class_name}: "
            f"{predictions[index]:.2%}"
        )

    if confidence < FRUIT_CONFIDENCE_THRESHOLD:
        print("\nWARNING: Low confidence prediction.")
        print("Manual verification recommended.")
    else:
        print("\nFruit identification completed.")

    print("=======================================")


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python test_fruit.py <image_path>")
        sys.exit(1)

    predict_fruit(sys.argv[1])
