
from pathlib import Path
from collections import Counter
import time

import numpy as np
import keras
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix

from config import FRUIT_MODEL_PATH, FRUIT_CLASSES, IMAGE_SIZE


DATASET_DIR = Path("Fruits-1")

TARGET_CLASSES = {
    "avocado": "avocado",
    "orange": "orange",
    "watermelon": "watermelon",
}

DATASET_CLASS_NAMES = [
    "Avocado", "Banana", "Blackberry", "Blueberry", "Cherry",
    "Coconut", "Cranberry", "Custard Apple", "Dragonfruit", "Durian",
    "Fig", "Golden Passion Fruit", "Golden Pitaya", "Grapes",
    "Green Apple", "Guava", "Jackfruit", "Kiwano", "Kiwi", "Lemon",
    "Lime", "Lychee", "Mango", "Mangosteen", "Musk Melon", "Orange",
    "Papaya", "Passion Fruit", "Peach", "Pear", "Persimmon",
    "Pineapple", "Plum", "Pomegranate", "Rambutan", "Raspberry",
    "Red Apple", "Rose Apple", "Soursop", "Starfruit", "Strawberry",
    "Watermelon"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PADDING = 0.08
BATCH_SIZE = 32


def extract_crop(image, coordinates):
    width, height = image.size

    if len(coordinates) == 4:
        xc, yc, bw, bh = coordinates

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

    elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
        xs = coordinates[0::2]
        ys = coordinates[1::2]

        x1 = min(xs) * width
        y1 = min(ys) * height
        x2 = max(xs) * width
        y2 = max(ys) * height

    else:
        raise ValueError("Unsupported annotation format")

    pad_x = (x2 - x1) * PADDING
    pad_y = (y2 - y1) * PADDING

    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid crop")

    return image.crop((x1, y1, x2, y2))


def preprocess(crop):
    crop = crop.resize(IMAGE_SIZE)
    return np.asarray(crop, dtype=np.float32) / 255.0


def main():
    print("=" * 55)
    print("EXTERNAL FRUIT MODEL EVALUATION")
    print("=" * 55)

    # Check dataset directory.
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR.resolve()}"
        )

    # Load model.
    print("\n[1/3] Loading model...")
    model = keras.models.load_model(FRUIT_MODEL_PATH)
    print("Model loaded successfully.")

    # Storage.
    all_images = []
    y_true = []
    all_splits = []

    split_counts = Counter()
    errors = Counter()
    skipped = Counter()

    # --------------------------------------------------
    # STEP 1: EXTRACT CROPS
    # --------------------------------------------------

    print("\n[2/3] Extracting fruit crops...")

    for split in ["train", "valid", "test"]:

        image_dir = DATASET_DIR / split / "images"
        label_dir = DATASET_DIR / split / "labels"

        print(f"\n--- {split.upper()} ---")

        if not image_dir.exists() or not label_dir.exists():
            print(f"Missing image or label directory for {split}.")
            skipped[f"{split}:missing_directory"] += 1
            continue

        image_paths = [
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"Images found: {len(image_paths)}")

        for image_path in tqdm(
            image_paths,
            desc=f"Extracting {split}",
            unit="image"
        ):

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                skipped["missing_annotation"] += 1
                continue

            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")

                    lines = label_path.read_text(
                        encoding="utf-8"
                    ).splitlines()

                    for line in lines:
                        parts = line.split()

                        if not parts:
                            continue

                        try:
                            class_id = int(parts[0])

                            if not 0 <= class_id < len(DATASET_CLASS_NAMES):
                                skipped["invalid_class_id"] += 1
                                continue

                            source_name = DATASET_CLASS_NAMES[class_id]
                            target_name = TARGET_CLASSES.get(
                                source_name.lower()
                            )

                            if target_name is None:
                                continue

                            coordinates = list(
                                map(float, parts[1:])
                            )

                            crop = extract_crop(image, coordinates)
                            processed_crop = preprocess(crop)

                            all_images.append(processed_crop)
                            y_true.append(target_name)
                            all_splits.append(split)

                            split_counts[split] += 1

                        except Exception as crop_error:
                            errors["invalid_annotation_or_crop"] += 1
                            continue

            except Exception as image_error:
                errors["image_read_error"] += 1
                print(
                    f"\nError reading {image_path.name}: {image_error}"
                )

        print(
            f"{split.upper()} crops extracted: "
            f"{split_counts[split]}"
        )

    print("\nExtraction summary:")
    print(f"Total crops: {len(all_images)}")

    for split in ["train", "valid", "test"]:
        print(f"{split}: {split_counts[split]}")

    print("\nSkipped:")
    for reason, count in skipped.items():
        print(f"{reason}: {count}")

    print("\nErrors:")
    for reason, count in errors.items():
        print(f"{reason}: {count}")

    if not all_images:
        raise RuntimeError(
            "No target fruit crops were extracted. "
            "Check the dataset structure and annotations."
        )

    # --------------------------------------------------
    # STEP 2: BATCH PREDICTION
    # --------------------------------------------------

    print("\n[3/3] Running batch predictions...")

    X = np.asarray(all_images, dtype=np.float32)

    print(f"Input shape: {X.shape}")
    print(f"Batch size: {BATCH_SIZE}")

    predictions = []

    start_time = time.time()

    for start in tqdm(
        range(0, len(X), BATCH_SIZE),
        desc="Predicting",
        unit="batch"
    ):

        batch = X[start:start + BATCH_SIZE]

        batch_predictions = model.predict(
            batch,
            verbose=0
        )

        predictions.extend(batch_predictions)

    elapsed = time.time() - start_time

    predictions = np.asarray(predictions)

    predicted_indices = np.argmax(predictions, axis=1)

    y_pred = [
        FRUIT_CLASSES[index]
        for index in predicted_indices
    ]

    confidence_scores = np.max(predictions, axis=1)

    # --------------------------------------------------
    # STEP 3: EVALUATION
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("EXTERNAL EVALUATION RESULTS")
    print("=" * 55)

    print(f"Total samples: {len(y_true)}")
    print(f"Prediction time: {elapsed:.2f} seconds")
    print(f"Average time per crop: {elapsed / len(y_true):.4f} seconds")

    print("\nSamples per split:")

    for split in ["train", "valid", "test"]:
        print(f"{split}: {split_counts[split]}")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=FRUIT_CLASSES,
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        y_true,
        y_pred,
        labels=FRUIT_CLASSES
    ))

    accuracy = np.mean(
        np.array(y_true) == np.array(y_pred)
    )

    print(f"\nOverall accuracy: {accuracy:.2%}")
    print(f"Average confidence: {np.mean(confidence_scores):.2%}")

    # Separate results by dataset split.
    print("\nAccuracy by split:")

    for split in ["train", "valid", "test"]:
        indices = [
            i for i, name in enumerate(all_splits)
            if name == split
        ]

        if not indices:
            print(f"{split}: No samples")
            continue

        split_accuracy = np.mean([
            y_true[i] == y_pred[i]
            for i in indices
        ])

        print(
            f"{split}: {split_accuracy:.2%} "
            f"({len(indices)} samples)"
        )

    print("\nClass order:", FRUIT_CLASSES)
    print("=" * 55)


if __name__ == "__main__":
    main()
