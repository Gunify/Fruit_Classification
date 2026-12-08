
from pathlib import Path
import numpy as np
import keras

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
DATASET_DIR = Path("dataset/processed/watermelon_condition")
MODEL_PATH = Path("models/weights/watermelon_condition_model.keras")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 25

CLASS_NAMES = ["matang", "tidak_matang"]

# Load datasets
train_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=True,
    seed=42,
)

val_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False,
)

test_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False,
)

print("\nClass mapping:")
for index, name in enumerate(CLASS_NAMES):
    print(f"{index}: {name}")

# Calculate class weights from training labels
train_labels = np.concatenate([
    labels.numpy() for _, labels in train_ds
])

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=train_labels,
)

class_weights = {
    index: weight
    for index, weight in enumerate(class_weights_array)
}

print("\nClass weights:", class_weights)

# Normalize pixel values to [0, 1]
normalization = keras.layers.Rescaling(1.0 / 255)

train_ds = train_ds.map(
    lambda images, labels: (normalization(images), labels)
)
val_ds = val_ds.map(
    lambda images, labels: (normalization(images), labels)
)
test_ds = test_ds.map(
    lambda images, labels: (normalization(images), labels)
)

# Data augmentation
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.08),
    keras.layers.RandomZoom(0.10),
])

# MobileNetV2 feature extractor
base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False

# Build model
inputs = keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)
x = base_model(x, training=False)
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dropout(0.3)(x)

outputs = keras.layers.Dense(
    len(CLASS_NAMES),
    activation="softmax",
)(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# Callbacks
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
    ),
    keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
    ),
]

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
)

# Load best checkpoint
print("\nLoading best saved model...")
best_model = keras.models.load_model(MODEL_PATH)

# Evaluate on test dataset
print("\nEvaluating on test dataset...")

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

probabilities = best_model.predict(test_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=CLASS_NAMES,
    zero_division=0,
))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print(f"\nModel saved at: {MODEL_PATH.resolve()}")
