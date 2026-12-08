
from pathlib import Path
from collections import Counter
from PIL import Image

SOURCE_DIR = Path("Avocado-detect-1")
OUTPUT_DIR = Path("dataset/processed/avocado_condition")

CLASS_MAPPING = {
    0: "busuk",
    1: "matang",
}

SPLIT_MAPPING = {
    "train": "train",
    "valid": "validation",
    "test": "test",
}

PADDING = 0.08


def convert_split(source_split, output_split):
    image_dir = SOURCE_DIR / source_split / "images"
    label_dir = SOURCE_DIR / source_split / "labels"

    counts = Counter()
    errors = 0

    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            width, height = image.size

            lines = label_path.read_text(encoding="utf-8").splitlines()

            for index, line in enumerate(lines):
                parts = line.split()

                if len(parts) != 5:
                    errors += 1
                    continue

                class_id = int(parts[0])

                if class_id not in CLASS_MAPPING:
                    errors += 1
                    continue

                x_center, y_center, box_width, box_height = map(
                    float, parts[1:]
                )

                x1 = (x_center - box_width / 2) * width
                y1 = (y_center - box_height / 2) * height
                x2 = (x_center + box_width / 2) * width
                y2 = (y_center + box_height / 2) * height

                pad_x = (x2 - x1) * PADDING
                pad_y = (y2 - y1) * PADDING

                x1 = max(0, int(x1 - pad_x))
                y1 = max(0, int(y1 - pad_y))
                x2 = min(width, int(x2 + pad_x))
                y2 = min(height, int(y2 + pad_y))

                if x2 <= x1 or y2 <= y1:
                    errors += 1
                    continue

                crop = image.crop((x1, y1, x2, y2))

                class_name = CLASS_MAPPING[class_id]
                output_class_dir = (
                    OUTPUT_DIR / output_split / class_name
                )
                output_class_dir.mkdir(parents=True, exist_ok=True)

                output_name = (
                    f"{image_path.stem}_{index}.jpg"
                )

                crop.save(output_class_dir / output_name, quality=95)
                counts[class_name] += 1

        except Exception as error:
            print(f"Error processing {image_path.name}: {error}")
            errors += 1

    return counts, errors


total = Counter()

for source_split, output_split in SPLIT_MAPPING.items():
    counts, errors = convert_split(source_split, output_split)
    total.update(counts)

    print(f"\n{output_split.upper()}")
    print(f"Busuk: {counts['busuk']}")
    print(f"Matang: {counts['matang']}")
    print(f"Errors: {errors}")

print("\n========== TOTAL ==========")
print(f"Busuk: {total['busuk']}")
print(f"Matang: {total['matang']}")
print(f"Total crops: {sum(total.values())}")
print(f"Output: {OUTPUT_DIR.resolve()}")
