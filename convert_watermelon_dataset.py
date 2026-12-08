from pathlib import Path
from collections import Counter
from PIL import Image

SOURCE_DIR = Path("Watermelon-Ripe-SemiRipe-UnRipe-6")
OUTPUT_DIR = Path("dataset/processed/watermelon_condition")

CLASS_MAPPING = {
    0: "matang",       # Ripe
    1: "tidak_matang", # unripe
}

SPLIT_MAPPING = {
    "train": "train",
    "valid": "validation",
    "test": "test",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PADDING = 0.08


def convert_split(source_split, output_split):
    image_dir = SOURCE_DIR / source_split / "images"
    label_dir = SOURCE_DIR / source_split / "labels"

    counts = Counter()
    errors = 0
    empty_files = 0

    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            width, height = image.size

            lines = [
                line.strip()
                for line in label_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]

            if not lines:
                empty_files += 1
                continue

            for index, line in enumerate(lines):
                parts = line.split()

                try:
                    class_id = int(parts[0])

                    if class_id not in CLASS_MAPPING:
                        raise ValueError("Unknown class ID")

                    coordinates = [float(x) for x in parts[1:]]

                    if len(coordinates) == 4:
                        # YOLO bounding box
                        x_center, y_center, box_width, box_height = coordinates

                        x1 = (x_center - box_width / 2) * width
                        y1 = (y_center - box_height / 2) * height
                        x2 = (x_center + box_width / 2) * width
                        y2 = (y_center + box_height / 2) * height

                    elif (
                        len(coordinates) >= 6
                        and len(coordinates) % 2 == 0
                    ):
                        # YOLO segmentation polygon
                        xs = coordinates[0::2]
                        ys = coordinates[1::2]

                        x1 = min(xs) * width
                        y1 = min(ys) * height
                        x2 = max(xs) * width
                        y2 = max(ys) * height

                    else:
                        raise ValueError("Unexpected annotation format")

                    pad_x = (x2 - x1) * PADDING
                    pad_y = (y2 - y1) * PADDING

                    x1 = max(0, int(x1 - pad_x))
                    y1 = max(0, int(y1 - pad_y))
                    x2 = min(width, int(x2 + pad_x))
                    y2 = min(height, int(y2 + pad_y))

                    if x2 <= x1 or y2 <= y1:
                        raise ValueError("Invalid crop dimensions")

                    crop = image.crop((x1, y1, x2, y2))

                    class_name = CLASS_MAPPING[class_id]

                    output_class_dir = (
                        OUTPUT_DIR / output_split / class_name
                    )
                    output_class_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    output_name = f"{image_path.stem}_{index}.jpg"

                    crop.save(
                        output_class_dir / output_name,
                        quality=95,
                    )

                    counts[class_name] += 1

                except (ValueError, IndexError) as error:
                    print(
                        f"Invalid annotation: "
                        f"{image_path.name}, line {index + 1}: {error}"
                    )
                    errors += 1

        except Exception as error:
            print(f"Image error: {image_path.name}: {error}")
            errors += 1

    return counts, errors, empty_files


total = Counter()
total_errors = 0
total_empty = 0

for source_split, output_split in SPLIT_MAPPING.items():
    counts, errors, empty_files = convert_split(
        source_split,
        output_split,
    )

    total.update(counts)
    total_errors += errors
    total_empty += empty_files

    print(f"\n{output_split.upper()}")
    print(f"Matang: {counts['matang']}")
    print(f"Tidak matang: {counts['tidak_matang']}")
    print(f"Errors: {errors}")
    print(f"Empty label files: {empty_files}")

print("\n========== TOTAL ==========")
print(f"Matang: {total['matang']}")
print(f"Tidak matang: {total['tidak_matang']}")
print(f"Total crops: {sum(total.values())}")
print(f"Total errors: {total_errors}")
print(f"Total empty label files: {total_empty}")
print(f"Output: {OUTPUT_DIR.resolve()}")
