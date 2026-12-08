
from pathlib import Path
from collections import Counter
import yaml

DATASET_DIR = Path("Watermelon-Ripe-SemiRipe-UnRipe-6")
YAML_PATH = DATASET_DIR / "data.yaml"

if not YAML_PATH.exists():
    raise FileNotFoundError(f"Could not find {YAML_PATH}")

with open(YAML_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

raw_names = config.get("names", [])

if isinstance(raw_names, dict):
    names = [
        raw_names.get(i, raw_names.get(str(i)))
        for i in range(len(raw_names))
    ]
else:
    names = list(raw_names)

print("CLASSES:")
for class_id, name in enumerate(names):
    print(f"  {class_id}: {name}")

print("\nDATASET SUMMARY")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "valid", "test"]:
    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    if not image_dir.exists():
        print(f"\n{split.upper()}: folder not found")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    class_counts = Counter()
    annotation_lines = 0
    box_lines = 0
    polygon_lines = 0
    invalid_lines = 0
    empty_files = 0
    missing_files = 0

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_files += 1
            continue

        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            empty_files += 1

        for line in lines:
            parts = line.split()

            try:
                class_id = int(parts[0])
                coordinates = [float(x) for x in parts[1:]]

                if not 0 <= class_id < len(names):
                    raise ValueError("Invalid class ID")

                if len(coordinates) == 4:
                    box_lines += 1
                elif (
                    len(coordinates) >= 6
                    and len(coordinates) % 2 == 0
                ):
                    polygon_lines += 1
                else:
                    raise ValueError("Unexpected annotation format")

                class_counts[class_id] += 1
                annotation_lines += 1

            except (ValueError, IndexError):
                invalid_lines += 1

    print(f"\n{split.upper()}")
    print(f"Images: {len(images)}")
    print(f"Annotations: {annotation_lines}")
    print(f"Bounding boxes: {box_lines}")
    print(f"Segmentation polygons: {polygon_lines}")
    print(f"Empty label files: {empty_files}")
    print(f"Missing label files: {missing_files}")
    print(f"Invalid annotation lines: {invalid_lines}")

    print("Class distribution:")
    for class_id, name in enumerate(names):
        print(f"  {name}: {class_counts[class_id]}")
