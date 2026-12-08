
"""Train Model 1: Fruit Recognition."""

import tensorflow as tf
import keras
from keras import layers

from config import (
    BASE_DIR,
    IMAGE_SIZE,
    FRUIT_CLASSES,
    FRUIT_MODEL_PATH,
)

# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = BASE_DIR / "dataset" / "processed" / "fruit_recognition"

BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

AUTOTUNE = tf.data.AUTOTUNE


# ==========================================
# MODEL ARCHITECTURE
# ==========================================

def build_model(num_classes: int):

    # Pretrained MobileNetV2 feature extractor
    base = keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base.trainable = False

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))

    # Data augmentation (training only)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)

    # Convert [0, 1] into [-1, 1]
    x = layers.Rescaling(
        scale=2.0,
        offset=-1.0
    )(x)

    # Extract image features
    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    # Classification output
    outputs = layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# DATASET LOADING
# ==========================================

def load_datasets():

    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "validation"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Dataset folders not found under {DATA_DIR}"
        )

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        seed=SEED,
        shuffle=True
    )

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    # Verify class ordering
    print("Training classes:", train_ds.class_names)
    print("Validation classes:", val_ds.class_names)
    print("Expected classes:", FRUIT_CLASSES)

    if train_ds.class_names != FRUIT_CLASSES:
        raise ValueError(
            "Training class order does not match config.FRUIT_CLASSES"
        )

    if val_ds.class_names != FRUIT_CLASSES:
        raise ValueError(
            "Validation class order does not match config.FRUIT_CLASSES"
        )

    # Normalize pixels from [0, 255] to [0, 1]
    train_ds = train_ds.map(
        lambda images, labels: (images / 255.0, labels),
        num_parallel_calls=AUTOTUNE
    )

    val_ds = val_ds.map(
        lambda images, labels: (images / 255.0, labels),
        num_parallel_calls=AUTOTUNE
    )

    # Improve data loading performance
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds


# ==========================================
# TRAINING
# ==========================================

def main():

    print("Loading datasets...")

    train_ds, val_ds = load_datasets()

    print("\nBuilding MobileNetV2 model...")

    model = build_model(len(FRUIT_CLASSES))

    model.summary()

    # Training callbacks
    callbacks = [

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6
        )

    ]

    print("\nStarting training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Save trained model
    FRUIT_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(FRUIT_MODEL_PATH)

    print("\nTraining completed!")
    print("Model saved to:", FRUIT_MODEL_PATH)

    return history


if __name__ == "__main__":
    main()
