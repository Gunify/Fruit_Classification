
"""Evaluate Model 1: Fruit Recognition."""

import numpy as np
import tensorflow as tf
import keras

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from config import (
    BASE_DIR,
    IMAGE_SIZE,
    FRUIT_CLASSES,
    FRUIT_MODEL_PATH
)

# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "fruit_recognition"
    / "validation"
)

BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


# ==========================================
# LOAD DATASET
# ==========================================

def load_test_dataset():

    dataset = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    if dataset.class_names != FRUIT_CLASSES:
        raise ValueError(
            f"Class mismatch: {dataset.class_names} "
            f"!= {FRUIT_CLASSES}"
        )

    # Normalize images to [0, 1]
    dataset = dataset.map(
        lambda images, labels: (images / 255.0, labels),
        num_parallel_calls=AUTOTUNE
    )

    return dataset.prefetch(AUTOTUNE)


# ==========================================
# EVALUATION
# ==========================================

def main():

    if not FRUIT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {FRUIT_MODEL_PATH}"
        )

    print("Loading trained model...")

    model = keras.models.load_model(FRUIT_MODEL_PATH)

    print("Loading validation dataset...")

    dataset = load_test_dataset()

    actual_labels = []
    predicted_labels = []

    print("\nRunning predictions...")

    for images, labels in dataset:

        predictions = model.predict(
            images,
            verbose=0
        )

        predicted_classes = np.argmax(
            predictions,
            axis=1
        )

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predicted_classes)

    actual_labels = np.array(actual_labels)
    predicted_labels = np.array(predicted_labels)

    # ======================================
    # METRICS
    # ======================================

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=range(len(FRUIT_CLASSES))
    )

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=range(len(FRUIT_CLASSES)),
        target_names=FRUIT_CLASSES,
        digits=4,
        zero_division=0
    )

    print("\n========== EVALUATION RESULTS ==========")

    print(f"\nAccuracy: {accuracy:.4%}")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print("Class order:", FRUIT_CLASSES)
    print(matrix)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
