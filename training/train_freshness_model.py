"""Train Model 2. Dataset layout:
dataset/processed/freshness/train/{fresh,overripe,rotten}/
dataset/processed/freshness/validation/{fresh,overripe,rotten}/

Each class must contain varied examples of watermelon, avocado, and orange.
"""
import keras
from keras import layers
from config import BASE_DIR, IMAGE_SIZE, FRESHNESS_MODEL_PATH

DATA_DIR = BASE_DIR / "dataset" / "processed" / "freshness"
BATCH_SIZE = 32
SEED = 42

def build_model(num_classes: int):
    base = keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def main():
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "validation"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Expected train and validation folders under {DATA_DIR}")
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", seed=SEED
    )
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )
    class_names = train_ds.class_names
    print("Class order (must match config.FRESHNESS_CLASSES):", class_names)
    model = build_model(len(class_names))
    model.fit(train_ds, validation_data=val_ds, epochs=10)
    FRESHNESS_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(FRESHNESS_MODEL_PATH)
    print("Saved:", FRESHNESS_MODEL_PATH)

if __name__ == "__main__":
    main()
