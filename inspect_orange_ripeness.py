
from pathlib import Path
from collections import Counter
import yaml

DATASET_DIR = Path("Orange-Ripeness-1")


def inspect_dataset():
    yaml_path = DATASET_DIR / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"data.yaml tidak ditemukan: {yaml_path}"
        )

    with open(yaml_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config["names"]

    print("=" * 55)
    print("INSPEKSI DATASET ORANGE RIPENESS")
    print("=" * 55)

    print("\nClass names:")

    if isinstance(names, dict):
        class_names = {
            int(key): value for key, value in names.items()
        }
    else:
        class_names = dict(enumerate(names))

    for class_id, name in class_names.items():
        print(f"{class_id}: {name}")

    print("\nDataset splits:")

    for split in ["train", "valid", "test"]:
        image_dir = DATASET_DIR / split / "images"
        label_dir = DATASET_DIR / split / "labels"

        if not image_dir.exists():
            print(f"\n{split.upper()}: Folder tidak ditemukan")
            continue

        images = list(image_dir.glob("*"))
        images = [
            p for p in images
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]

        label_files = list(label_dir.glob("*.txt")) if label_dir.exists() else []

        counts = Counter()
        empty_labels = 0
        invalid_lines = 0
        missing_labels = 0
        total_annotations = 0
        polygons = 0
        boxes = 0

        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                missing_labels += 1
                continue

            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()

            if not any(line.strip() for line in lines):
                empty_labels += 1
                continue

            for line in lines:
                parts = line.split()

                if len(parts) < 5:
                    invalid_lines += 1
                    continue

                try:
                    class_id = int(parts[0])
                    coordinates = list(map(float, parts[1:]))

                    if class_id not in class_names:
                        invalid_lines += 1
                        continue

                    if len(coordinates) == 4:
                        boxes += 1
                    elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                        polygons += 1
                    else:
                        invalid_lines += 1
                        continue

                    counts[class_names[class_id]] += 1
                    total_annotations += 1

                except (ValueError, IndexError):
                    invalid_lines += 1

        print(f"\n--- {split.upper()} ---")
        print(f"Images: {len(images)}")
        print(f"Label files: {len(label_files)}")
        print(f"Total annotations: {total_annotations}")
        print(f"Bounding boxes: {boxes}")
        print(f"Polygons: {polygons}")
        print(f"Empty label files: {empty_labels}")
        print(f"Missing label files: {missing_labels}")
        print(f"Invalid annotation lines: {invalid_lines}")

        print("\nClass distribution:")

        for class_id, name in class_names.items():
            print(f"{name}: {counts[name]}")

    print("\n" + "=" * 55)
    print("INSPEKSI SELESAI")
    print("=" * 55)


if __name__ == "__main__":
    inspect_dataset()
