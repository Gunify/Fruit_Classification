
from pathlib import Path
from collections import Counter
import yaml

from PIL import Image

SOURCE_DIR = Path("Orange-Ripeness-1")
OUTPUT_DIR = Path("dataset/processed/orange_ripeness")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PADDING = 0.08

CLASS_MAPPING = {
    "ripe orange": "matang",
    "unripe orange": "tidak_matang",
    "rotten orange": "busuk",
}

SPLIT_MAPPING = {
    "train": "train",
    "valid": "validation",
    "test": "test",
}


def get_class_names():
    yaml_path = SOURCE_DIR / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data["names"]

    if isinstance(names, dict):
        return {int(key): value for key, value in names.items()}

    return dict(enumerate(names))


def extract_crop(image, coordinates):
    width, height = image.size

    if len(coordinates) == 4:
        # YOLO bounding box: x_center, y_center, width, height
        xc, yc, bw, bh = coordinates

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

    elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
        # YOLO segmentation polygon
        xs = coordinates[0::2]
        ys = coordinates[1::2]

        x1 = min(xs) * width
        y1 = min(ys) * height
        x2 = max(xs) * width
        y2 = max(ys) * height

    else:
        raise ValueError("Format anotasi tidak didukung")

    # Add padding around the fruit.
    pad_x = (x2 - x1) * PADDING
    pad_y = (y2 - y1) * PADDING

    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Area crop tidak valid")

    return image.crop((x1, y1, x2, y2))


def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {SOURCE_DIR}"
        )

    class_names = get_class_names()

    print("=" * 55)
    print("KONVERSI DATASET ORANGE RIPENESS")
    print("=" * 55)

    print("\nPemetaan kelas:")

    for class_id, original_name in class_names.items():
        target = CLASS_MAPPING.get(original_name.lower())

        if target is None:
            raise ValueError(
                f"Kelas tidak dikenal: {original_name}"
            )

        print(f"{original_name} -> {target}")

    # Create output folders.
    for split in SPLIT_MAPPING.values():
        for class_name in CLASS_MAPPING.values():
            (OUTPUT_DIR / split / class_name).mkdir(
                parents=True,
                exist_ok=True
            )

    counts = Counter()
    errors = Counter()
    saved_files = set()

    total_images = 0

    for source_split, output_split in SPLIT_MAPPING.items():

        image_dir = SOURCE_DIR / source_split / "images"
        label_dir = SOURCE_DIR / source_split / "labels"

        print(f"\nMemproses {source_split.upper()}...")

        if not image_dir.exists() or not label_dir.exists():
            print("Folder gambar atau label tidak ditemukan.")
            continue

        image_paths = [
            path for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"Jumlah gambar: {len(image_paths)}")

        for image_path in image_paths:
            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                errors["missing_label"] += 1
                continue

            try:
                with Image.open(image_path) as source_image:
                    image = source_image.convert("RGB")

                    lines = label_path.read_text(
                        encoding="utf-8"
                    ).splitlines()

                    for index, line in enumerate(lines):
                        parts = line.split()

                        if not parts:
                            continue

                        try:
                            class_id = int(parts[0])

                            if class_id not in class_names:
                                errors["invalid_class"] += 1
                                continue

                            original_name = class_names[class_id]
                            target_class = CLASS_MAPPING.get(
                                original_name.lower()
                            )

                            if target_class is None:
                                errors["unmapped_class"] += 1
                                continue

                            coordinates = list(
                                map(float, parts[1:])
                            )

                            crop = extract_crop(
                                image,
                                coordinates
                            )

                            output_path = (
                                OUTPUT_DIR
                                / output_split
                                / target_class
                                / f"{image_path.stem}_{index}.jpg"
                            )

                            if output_path in saved_files:
                                errors["duplicate_output"] += 1
                                continue

                            crop.save(
                                output_path,
                                format="JPEG",
                                quality=95
                            )

                            saved_files.add(output_path)
                            counts[(output_split, target_class)] += 1

                        except Exception:
                            errors["invalid_annotation_or_crop"] += 1

            except Exception:
                errors["image_read_error"] += 1

            total_images += 1

        print(f"{source_split.upper()} selesai.")

    print("\n" + "=" * 55)
    print("HASIL KONVERSI")
    print("=" * 55)

    for split in ["train", "validation", "test"]:
        print(f"\n{split.upper()}:")

        for class_name in ["matang", "tidak_matang", "busuk"]:
            print(
                f"{class_name}: "
                f"{counts[(split, class_name)]}"
            )

    print(f"\nTotal gambar sumber diproses: {total_images}")
    print(f"Total crop berhasil dibuat: {sum(counts.values())}")

    print("\nKesalahan:")

    if errors:
        for reason, count in errors.items():
            print(f"{reason}: {count}")
    else:
        print("Tidak ada.")

    print("\nLokasi hasil:", OUTPUT_DIR.resolve())
    print("=" * 55)


if __name__ == "__main__":
    main()
