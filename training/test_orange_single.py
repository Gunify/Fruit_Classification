
from pathlib import Path
import sys

import numpy as np
import keras
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "weights" / "orange_ripeness_model.keras"
)

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "busuk",
    "matang",
    "tidak_matang"
]

CONFIDENCE_THRESHOLD = 0.75


def predict_orange(image_path):

    print("=" * 50)
    print("PENGUJIAN MODEL ORANGE RIPENESS")
    print("=" * 50)

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Gambar tidak ditemukan: {image_path}"
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    print("\nMemuat model...")
    model = keras.models.load_model(MODEL_PATH)

    print("Memuat gambar...")

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        original_size = image.size
        image = image.resize(IMAGE_SIZE)

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    batch = np.expand_dims(array, axis=0)

    print("Menjalankan prediksi...")

    probabilities = model.predict(batch, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index])

    print("\nHasil probabilitas:")

    for class_name, probability in zip(
        CLASS_NAMES,
        probabilities
    ):
        print(f"{class_name:15}: {probability:.2%}")

    print("\n" + "=" * 50)
    print("HASIL PREDIKSI")
    print("=" * 50)

    translations = {
        "busuk": "Busuk",
        "matang": "Matang",
        "tidak_matang": "Belum matang"
    }

    print("Gambar          :", image_path.name)
    print("Ukuran asli     :", original_size)
    print("Kondisi         :", translations[predicted_class])
    print(f"Keyakinan       : {confidence:.2%}")

    if confidence < CONFIDENCE_THRESHOLD:
        print("Status          : Perlu pemeriksaan manual")
    else:
        print("Status          : Prediksi memenuhi ambang keyakinan")

    print("=" * 50)


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Gunakan: python -m training.test_orange_single <path_gambar>")
        sys.exit(1)

    predict_orange(sys.argv[1])
