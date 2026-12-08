
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("jeruk-1")

SPLITS = ["train", "valid", "test"]

CLASS_NAMES = {
    0: "jeruk matang",
    1: "jeruk mentah",
    2: "jeruk_busuk",
    3: "jeruk_matang",
    4: "jeruk_mentah",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

for split in SPLITS:
    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    image_files = [
        f for f in image_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]

    class_counts = Counter()
    empty_labels = 0
    missing_labels = 0
    invalid_lines = 0

    for image_path in image_files:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_labels += 1
            continue

        lines = label_path.read_text().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:
            parts = line.split()

            try:
                class_id = int(parts[0])
                if class_id not in CLASS_NAMES or len(parts) != 5:
                    invalid_lines += 1
                    continue

                class_counts[class_id] += 1

            except (ValueError, IndexError):
                invalid_lines += 1

    print(f"\n===== {split.upper()} =====")
    print("Images:", len(image_files))
    print("Missing label files:", missing_labels)
    print("Empty label files:", empty_labels)
    print("Invalid annotation lines:", invalid_lines)

    for class_id, name in CLASS_NAMES.items():
        print(f"{class_id} - {name}: {class_counts[class_id]} annotations")

    print("Total annotations:", sum(class_counts.values()))
