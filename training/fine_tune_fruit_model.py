"""Fine-tune fruit recognition on both clean images and annotated camera scenes.

The annotated detection test split is deliberately never read here.
"""

from pathlib import Path
import random

import keras
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report

from config import (
    BASE_DIR, FRUIT_CLASSES, FRUIT_CROP_MODEL_PATH, FRUIT_MODEL_PATH, IMAGE_SIZE
)


DETECTION_DIR = BASE_DIR / "dataset" / "processed" / "fruit_detection"
CLASSIFICATION_DIR = BASE_DIR / "dataset" / "processed" / "fruit_recognition"
ORANGE_DIR = BASE_DIR / "dataset" / "processed" / "orange_ripeness"
CANDIDATE_PATH = FRUIT_CROP_MODEL_PATH.with_name("fruit_model_candidate.keras")
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42

# fruit_detection/data.yaml class order: orange, avocado, watermelon.
DETECTION_TO_CLASSIFIER = {0: 1, 1: 0, 2: 2}


def iter_crops(split):
    """Yield annotated fruit boxes as classifier inputs and class indices."""
    image_dir = DETECTION_DIR / split / "images"
    label_dir = DETECTION_DIR / split / "labels"
    for image_path in sorted(image_dir.iterdir()):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not image_path.is_file() or not label_path.is_file():
            continue
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                width, height = image.size
                for row in label_path.read_text(encoding="utf-8").splitlines():
                    values = row.split()
                    if len(values) < 5:
                        continue
                    class_id = int(float(values[0]))
                    if class_id not in DETECTION_TO_CLASSIFIER:
                        continue
                    xc, yc, box_w, box_h = map(float, values[1:5])
                    x1 = max(0, int((xc - box_w / 2) * width))
                    y1 = max(0, int((yc - box_h / 2) * height))
                    x2 = min(width, int((xc + box_w / 2) * width))
                    y2 = min(height, int((yc + box_h / 2) * height))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    # Keep a little scene context to reflect phone photos.
                    pad_x = int((x2 - x1) * 0.08)
                    pad_y = int((y2 - y1) * 0.08)
                    crop = image.crop((
                        max(0, x1 - pad_x), max(0, y1 - pad_y),
                        min(width, x2 + pad_x), min(height, y2 + pad_y),
                    )).resize(IMAGE_SIZE)
                    pixels = np.asarray(crop, dtype=np.float32)
                    yield pixels, np.int32(DETECTION_TO_CLASSIFIER[class_id])
        except (OSError, ValueError):
            continue


def iter_orange_photos(split):
    """Yield full-frame orange photos; ripeness labels all map to orange."""
    paths = []
    for condition in ("busuk", "matang", "tidak_matang"):
        paths.extend(sorted((ORANGE_DIR / split / condition).glob("*")))
    paths = [path for path in paths if path.is_file()]
    if split == "train":
        # Limit the additional source to keep fruit classes reasonably balanced.
        rng = random.Random(SEED)
        sampled = []
        for condition in ("busuk", "matang", "tidak_matang"):
            candidates = [p for p in paths if p.parent.name == condition]
            sampled.extend(rng.sample(candidates, min(200, len(candidates))))
        paths = sampled
    for path in paths:
        try:
            with Image.open(path) as source:
                image = source.convert("RGB").resize(IMAGE_SIZE)
                yield np.asarray(image, dtype=np.float32), np.int32(1)
        except (OSError, ValueError):
            continue


def crop_dataset(split, shuffle=False):
    detection_split = {"validation": "valid"}.get(split, split)
    dataset = tf.data.Dataset.from_generator(
        lambda: iter_crops(detection_split),
        output_signature=(
            tf.TensorSpec((*IMAGE_SIZE, 3), tf.float32),
            tf.TensorSpec((), tf.int32),
        ),
    )
    if shuffle:
        dataset = dataset.shuffle(512, seed=SEED, reshuffle_each_iteration=True)
    return dataset


def orange_photo_dataset(split, shuffle=False):
    dataset = tf.data.Dataset.from_generator(
        lambda: iter_orange_photos(split),
        output_signature=(
            tf.TensorSpec((*IMAGE_SIZE, 3), tf.float32),
            tf.TensorSpec((), tf.int32),
        ),
    )
    if shuffle:
        dataset = dataset.shuffle(512, seed=SEED, reshuffle_each_iteration=True)
    return dataset


def directory_dataset(split, shuffle=False):
    directory = CLASSIFICATION_DIR / split
    dataset = keras.utils.image_dataset_from_directory(
        directory,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=FRUIT_CLASSES,
        shuffle=shuffle,
        seed=SEED,
        verbose=False,
    )
    return dataset.unbatch()


def build_mixed_dataset(split, shuffle=False):
    mixed = (
        directory_dataset(split, shuffle)
        .concatenate(crop_dataset(split, shuffle))
        .concatenate(orange_photo_dataset(split, shuffle))
    )
    if shuffle:
        mixed = mixed.shuffle(1024, seed=SEED, reshuffle_each_iteration=True)
    mixed = mixed.map(lambda image, label: (image / 255.0, label),
                      num_parallel_calls=tf.data.AUTOTUNE)
    return mixed.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def evaluate(model, images, labels, title):
    probabilities = model.predict(images, batch_size=BATCH_SIZE, verbose=0)
    predictions = probabilities.argmax(axis=1)
    print(f"\n{title}: {accuracy_score(labels, predictions):.2%} accuracy "
          f"({len(labels)} crops)")
    print(classification_report(
        labels, predictions, labels=range(len(FRUIT_CLASSES)),
        target_names=FRUIT_CLASSES, digits=3, zero_division=0,
    ))


def main():
    if not FRUIT_MODEL_PATH.is_file():
        raise FileNotFoundError(FRUIT_MODEL_PATH)
    model = keras.models.load_model(FRUIT_MODEL_PATH)

    backbone = model.get_layer("mobilenetv2_1.00_224")
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    train = build_mixed_dataset("train", shuffle=True)
    validation = build_mixed_dataset("validation", shuffle=False)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            CANDIDATE_PATH, monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=1, min_lr=1e-7
        ),
    ]
    model.fit(train, validation_data=validation, epochs=EPOCHS,
              callbacks=callbacks, verbose=1)

    best = keras.models.load_model(CANDIDATE_PATH)
    ext_images, ext_labels = zip(*iter_crops("valid"))
    evaluate(best, np.stack(ext_images) / 255.0, np.asarray(ext_labels),
             "External camera-style validation")

    orange_images, orange_labels = zip(*iter_orange_photos("validation"))
    evaluate(best, np.stack(orange_images) / 255.0, np.asarray(orange_labels),
             "Full-frame orange validation")

    base_images, base_labels = [], []
    for images, labels in directory_dataset("validation", shuffle=False).batch(BATCH_SIZE):
        base_images.extend(images.numpy() / 255.0)
        base_labels.extend(labels.numpy())
    evaluate(best, np.asarray(base_images), np.asarray(base_labels),
             "Original fruit validation")
    print(f"Candidate saved to: {CANDIDATE_PATH}")


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(SEED)
    main()
