
from pathlib import Path
import argparse
import keras

from config import (
    FRUIT_MODEL_PATH,
    ORANGE_CONDITION_MODEL_PATH,
    AVOCADO_CONDITION_MODEL_PATH,
    WATERMELON_CONDITION_MODEL_PATH,
    ORANGE_CONDITION_CLASSES,
    AVOCADO_CONDITION_CLASSES,
    WATERMELON_CONDITION_CLASSES,
)

from functions.image_processing import (
    load_image,
    validate_image,
    preprocess_image,
)

from functions.fruit_identification import identify_fruit
from functions.freshness_classification import classify_freshness
from functions.decision_system import make_decision
from functions.recommendation import (
    generate_recommendation,
    display_result,
)


BASE_DIR = Path(__file__).resolve().parent


def load_required_model(model_path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    return keras.models.load_model(model_path)


def main(image_path: str) -> dict:
    """Menjalankan seluruh proses pemeriksaan buah."""

    # Memuat dan memvalidasi gambar
    image = load_image(image_path)

    if image is None or not validate_image(image):
        raise ValueError(
            f"Gambar tidak dapat dibaca atau tidak valid: {image_path}"
        )

    processed_image = preprocess_image(image)

    # Model 1: Identifikasi jenis buah
    fruit_model = load_required_model(FRUIT_MODEL_PATH)
    fruit_result = identify_fruit(processed_image, fruit_model)

    if not fruit_result["success"]:
        decision = make_decision("unknown", "unknown")

        result = generate_recommendation(
            fruit="unknown",
            condition="unknown",
            decision=decision,
            fruit_confidence=fruit_result["confidence"],
        )

        display_result(result)
        return result

    fruit = fruit_result["fruit"]

    # Memilih model kondisi berdasarkan jenis buah
    if fruit == "orange":
        condition_model_path = ORANGE_CONDITION_MODEL_PATH
        condition_classes = ORANGE_CONDITION_CLASSES

    elif fruit == "avocado":
        condition_model_path = AVOCADO_CONDITION_MODEL_PATH
        condition_classes = AVOCADO_CONDITION_CLASSES

    elif fruit == "watermelon":
        condition_model_path = WATERMELON_CONDITION_MODEL_PATH
        condition_classes = WATERMELON_CONDITION_CLASSES

    else:
        raise ValueError(
            f"Jenis buah tidak didukung: {fruit}"
        )

    # Memuat dan menjalankan model kondisi buah
    condition_model = load_required_model(condition_model_path)

    condition_result = classify_freshness(
        processed_image,
        condition_model,
        condition_classes,
    )

    condition = condition_result["condition"]

    # Menentukan keputusan berdasarkan hasil klasifikasi
    decision = make_decision(fruit, condition)

    # Menghasilkan rekomendasi akhir
    result = generate_recommendation(
        fruit=fruit,
        condition=condition,
        decision=decision,
        fruit_confidence=fruit_result["confidence"],
        condition_confidence=condition_result["confidence"],
    )

    display_result(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sistem Pemeriksaan Kualitas Buah"
    )

    parser.add_argument(
        "image",
        help="Lokasi file gambar buah yang ingin diperiksa",
    )

    args = parser.parse_args()
    main(args.image)
