
from pathlib import Path
import argparse
import keras
from ultralytics import YOLO

from config import (
    FRUIT_MODEL_PATH,
    FRUIT_CROP_MODEL_PATH,
    FRUIT_DETECTOR_PATH,
    ORANGE_CONDITION_MODEL_PATH,
    AVOCADO_CONDITION_MODEL_PATH,
    WATERMELON_CONDITION_MODEL_PATH,
)

from functions.image_processing import (
    load_image,
    validate_image,
    preprocess_image,
)

from functions.fruit_identification import identify_fruit, detect_primary_fruit
from functions.freshness_classification import classify_freshness
from functions.decision_system import make_decision
from functions.recommendation import (
    generate_recommendation,
    display_result,
)


def load_required_model(model_path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    return keras.models.load_model(model_path)


def main(image_path: str) -> dict:
    """Menjalankan seluruh proses pemeriksaan buah."""

    # 1. Memuat dan memvalidasi gambar
    image = load_image(image_path)

    if image is None or not validate_image(image):
        raise ValueError(
            f"Gambar tidak dapat dibaca atau tidak valid: {image_path}"
        )

    # Use a detector to isolate a fruit in ordinary camera framing. The
    # original classifier remains the fallback for images with no box.
    detector = YOLO(str(FRUIT_DETECTOR_PATH))
    fruit_crop = detect_primary_fruit(image, detector)
    inference_image = fruit_crop or image
    processed_image = preprocess_image(inference_image)

    # This model was fine-tuned on both camera crops and full-frame orange photos.
    fruit_model = load_required_model(FRUIT_CROP_MODEL_PATH)

    fruit_result = identify_fruit(
        processed_image,
        fruit_model
    )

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

    # 3. Memilih model kondisi berdasarkan jenis buah
    condition_models = {
        "orange": (
            ORANGE_CONDITION_MODEL_PATH,
            ["busuk", "matang", "tidak_matang"],
        ),
        "avocado": (
            AVOCADO_CONDITION_MODEL_PATH,
            ["busuk", "matang"],
        ),
        "watermelon": (
            WATERMELON_CONDITION_MODEL_PATH,
            ["matang", "tidak_matang"],
        ),
    }

    if fruit not in condition_models:
        raise ValueError(
            f"Jenis buah tidak didukung: {fruit}"
        )

    condition_model_path, condition_classes = condition_models[fruit]

    # 4. Memuat model kondisi buah
    condition_model = load_required_model(
        condition_model_path
    )

    # 5. Klasifikasi kondisi buah
    condition_result = classify_freshness(
        processed_image,
        condition_model,
        condition_classes,
    )

    # 6. Menangani prediksi dengan keyakinan rendah
    if not condition_result["success"]:
        condition = "unknown"
    else:
        condition = condition_result["condition"]

    # 7. Menentukan keputusan
    decision = make_decision(
        fruit,
        condition
    )

    # 8. Menghasilkan rekomendasi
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
