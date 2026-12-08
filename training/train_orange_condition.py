
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "processed" / "orange_condition"

MODEL_DIR = BASE_DIR / "models" / "weights"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "orange_condition_model.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 25

CLASS_NAMES = [
    "busuk",
    "matang",
    "tidak_matang"
]

SEED = 42

tf.keras.utils.set_random_seed(SEED)


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

def load_datasets():

    train_ds = keras.utils.image_dataset_from_directory(
        DATASET_DIR / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_names=CLASS_NAMES,
        shuffle=True,
        seed=SEED
    )

    val_ds = keras.utils.image_dataset_from_directory(
        DATASET_DIR / "validation",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_names=CLASS_NAMES,
        shuffle=False
    )

    test_ds = keras.utils.image_dataset_from_directory(
        DATASET_DIR / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_names=CLASS_NAMES,
        shuffle=False
    )

    print("\nClass order:", train_ds.class_names)

    # Normalize images from [0, 255] to [0, 1]
    normalization = layers.Rescaling(1.0 / 255)

    train_ds = train_ds.map(
        lambda x, y: (normalization(x), y)
    )

    val_ds = val_ds.map(
        lambda x, y: (normalization(x), y)
    )

    test_ds = test_ds.map(
        lambda x, y: (normalization(x), y)
    )

    return train_ds, val_ds, test_ds


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(train_ds):

    labels = np.concatenate([
        labels.numpy()
        for _, labels in train_ds
    ])

    classes = np.unique(labels)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }

    print("\nClass weights:")

    for class_id, weight in class_weights.items():
        print(f"{CLASS_NAMES[class_id]}: {weight:.3f}")

    return class_weights


# --------------------------------------------------
# BUILD MODEL
# --------------------------------------------------

def build_model():

    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
    ], name="augmentation")

    base_model = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = keras.Input(shape=(224, 224, 3))

    x = augmentation(inputs)

    # Convert [0, 1] to [-1, 1] for MobileNetV2
    x = layers.Rescaling(
        scale=2.0,
        offset=-1.0
    )(x)

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        len(CLASS_NAMES),
        activation="softmax"
    )(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def main():

    print("Loading orange condition dataset...")

    train_ds, val_ds, test_ds = load_datasets()

    class_weights = calculate_class_weights(train_ds)

    model = build_model()

    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6
        ),

        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nStarting orange condition training...")

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )

    print("\nLoading best saved model...")

    model = keras.models.load_model(MODEL_PATH)

    # --------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------

    print("\nEvaluating on test dataset...")

    predictions = model.predict(test_ds, verbose=0)

    predicted_labels = np.argmax(predictions, axis=1)

    actual_labels = np.concatenate([
        labels.numpy()
        for _, labels in test_ds
    ])

    print("\nClassification Report:")

    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=list(range(len(CLASS_NAMES)))
    ))

    print("\nModel saved at:", MODEL_PATH)


if __name__ == "__main__":
    main()
