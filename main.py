#tinkat kematangan kasih diskon, tidak matang diolah dulu, matang langsung makan, busuk tidak
from pathlib import Path
import argparse
import keras
from PIL import ImageDraw, ImageFont
from ultralytics import YOLO

from config import (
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

from functions.fruit_identification import identify_fruit, detect_fruits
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


def save_annotated_image(image, fruit_results, output_path):
    """Save a copy of the input with every detected box and its predictions."""
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font_size = max(12, min(32, output.width // 45))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    fruit_names = {
        "orange": "Jeruk",
        "avocado": "Alpukat",
        "watermelon": "Semangka",
        "unknown": "Tidak diketahui",
    }
    condition_names = {
        "matang": "Matang",
        "tidak_matang": "Belum matang",
        "busuk": "Busuk",
        "unknown": "Tidak diketahui",
    }
    condition_colors = {
        "matang": (35, 145, 75),
        "tidak_matang": (210, 135, 25),
        "busuk": (190, 45, 45),
        "unknown": (90, 90, 90),
    }

    for item in fruit_results:
        fruit = item["fruit_result"]["fruit"]
        condition = item["condition"]
        confidence = item["condition_confidence"]
        confidence_text = (
            f"{confidence:.1%}" if confidence is not None else "N/A"
        )
        label = (
            f"{fruit_names.get(fruit, fruit)} | "
            f"{condition_names.get(condition, condition)}\n"
            f"Keyakinan Kondisi: {confidence_text}"
        )
        color = condition_colors.get(condition, condition_colors["unknown"])

        if item["box"] is None:
            text_box = draw.multiline_textbbox((0, 0), label, font=font, spacing=2)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
            label_left = min(8, max(0, output.width - text_width - 16))
            draw.rectangle(
                (label_left, 8, label_left + text_width + 16, text_height + 22),
                fill=color,
            )
            draw.multiline_text(
                (label_left + 8, 14), label, fill="white", font=font, spacing=2
            )
            continue

        x1, y1, x2, y2 = item["box"]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
        text_box = draw.multiline_textbbox((0, 0), label, font=font, spacing=2)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        label_top = max(0, y1 - text_height - 12)
        label_left = min(x1, max(0, output.width - text_width - 16))
        draw.rectangle(
            (label_left, label_top, label_left + text_width + 16,
             label_top + text_height + 10),
            fill=color,
        )
        draw.multiline_text(
            (label_left + 8, label_top + 4), label, fill="white", font=font,
            spacing=2,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.save(output_path)
    return str(output_path)


def main(image_path: str) -> dict:
    """Menjalankan seluruh proses pemeriksaan buah."""

    # 1. Memuat dan memvalidasi gambar
    image = load_image(image_path)

    if image is None or not validate_image(image):
        raise ValueError(
            f"Gambar tidak dapat dibaca atau tidak valid: {image_path}"
        )

    # Detect every fruit; classify each crop and keep the strongest detection
    # as the primary result shown in the console.
    detector = YOLO(str(FRUIT_DETECTOR_PATH))
    fruit_model = load_required_model(FRUIT_CROP_MODEL_PATH)
    detections = detect_fruits(image, detector)
    if not detections:
        # Keep a full-frame fallback when the detector misses the fruit.
        detections = [{
            "box": None,
            "crop": image,
            "detector_confidence": None,
        }]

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

    condition_model_cache = {}
    fruit_results = []
    for detection in detections:
        processed_image = preprocess_image(detection["crop"])
        fruit_result = identify_fruit(processed_image, fruit_model)
        fruit = fruit_result["fruit"]
        condition_result = None
        condition = "unknown"
        condition_confidence = None

        if fruit_result["success"]:
            condition_model_path, condition_classes = condition_models[fruit]
            if fruit not in condition_model_cache:
                condition_model_cache[fruit] = load_required_model(
                    condition_model_path
                )
            condition_result = classify_freshness(
                processed_image,
                condition_model_cache[fruit],
                condition_classes,
            )
            condition = condition_result["condition"]
            condition_confidence = condition_result["confidence"]

        fruit_results.append({
            "box": detection["box"],
            "detector_confidence": detection["detector_confidence"],
            "fruit_result": fruit_result,
            "condition_result": condition_result,
            "condition": condition,
            "condition_confidence": condition_confidence,
        })

    primary = fruit_results[0]
    fruit = primary["fruit_result"]["fruit"]
    condition = primary["condition"]
    decision = make_decision(fruit, condition)
    output_path = Path(__file__).resolve().parent / "results" / "predictions" / (
        f"{Path(image_path).stem}_hasil.png"
    )
    annotated_image = save_annotated_image(image, fruit_results, output_path)

    result = generate_recommendation(
        fruit=fruit,
        condition=condition,
        decision=decision,
        fruit_confidence=primary["fruit_result"]["confidence"],
        condition_confidence=primary["condition_confidence"],
        annotated_image=annotated_image,
    )

    result["detections"] = [
        {
            "fruit": item["fruit_result"]["fruit"],
            "condition": item["condition"],
            "fruit_confidence": item["fruit_result"]["confidence"],
            "condition_confidence": item["condition_confidence"],
            "box": item["box"],
            "detector_confidence": item["detector_confidence"],
        }
        for item in fruit_results
    ]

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
