
from pathlib import Path
from collections import Counter
from PIL import Image

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SOURCE_DIR = Path("jeruk-1")
OUTPUT_DIR = Path("dataset/processed/orange_condition")

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Merge duplicate Roboflow labels
CLASS_MAPPING = {
    0: "matang",
    1: "tidak_matang",
    2: "busuk",
    3: "matang",
    4: "tidak_matang",
}

# Extra space around each detected orange
CROP_PADDING = 0.08


# --------------------------------------------------
# ANNOTATION PARSING
# --------------------------------------------------

def parse_annotation(line):
    """
    Supports:
    1. YOLO bounding box: 5 values
    2. YOLO segmentation polygon: class ID + coordinate pairs

    Returns class_id, normalized bounding rectangle.
    """

    parts = line.split()

    if len(parts) < 5:
        raise ValueError("Too few annotation values")

    class_id = int(parts[0])

    if class_id not in CLASS_MAPPING:
        raise ValueError(f"Unknown class ID: {class_id}")

    values = [float(value) for value in parts[1:]]

    # Standard YOLO bounding box
    if len(parts) == 5:
        center_x, center_y, width, height = values

        if width <= 0 or height <= 0:
            raise ValueError("Invalid bounding box dimensions")

        x_min = center_x - width / 2
        y_min = center_y - height / 2
        x_max = center_x + width / 2
        y_max = center_y + height / 2

    # YOLO segmentation polygon
    elif len(parts) >= 7 and len(values) % 2 == 0:
        x_coordinates = values[0::2]
        y_coordinates = values[1::2]

        x_min = min(x_coordinates)
        y_min = min(y_coordinates)
        x_max = max(x_coordinates)
        y_max = max(y_coordinates)

    else:
        raise ValueError("Unrecognized annotation format")

    coordinates = [x_min, y_min, x_max, y_max]

    if not all(0 <= value <= 1 for value in coordinates):
        raise ValueError("Coordinates outside normalized image bounds")

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Invalid crop dimensions")

    return class_id, coordinates


# --------------------------------------------------
# IMAGE CROPPING
# --------------------------------------------------

def crop_orange(image, coordinates):
    image_width, image_height = image.size

    x_min, y_min, x_max, y_max = coordinates

    # Convert normalized coordinates to pixels
    x_min *= image_width
    x_max *= image_width
    y_min *= image_height
    y_max *= image_height

    # Add padding around the orange
    width = x_max - x_min
    height = y_max - y_min

    x_min -= width * CROP_PADDING
    x_max += width * CROP_PADDING
    y_min -= height * CROP_PADDING
    y_max += height * CROP_PADDING

    # Keep crop inside the image
    x_min = max(0, int(x_min))
    y_min = max(0, int(y_min))
    x_max = min(image_width, int(x_max + 0.999))
    y_max = min(image_height, int(y_max + 0.999))

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Crop has zero area")

    return image.crop((x_min, y_min, x_max, y_max))


# --------------------------------------------------
# DATASET CONVERSION
# --------------------------------------------------

def main():
    total_stats = Counter()

    for split in SPLITS:
        image_dir = SOURCE_DIR / split / "images"
        label_dir = SOURCE_DIR / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            print(f"Skipping missing split: {split}")
            continue

        output_split = (
            "validation" if split == "valid" else split
        )

        image_files = [
            path for path in image_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"\nProcessing {split.upper()}...")
        print("Images found:", len(image_files))

        for image_path in image_files:
            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                total_stats["missing_labels"] += 1
                continue

            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()

            if not lines:
                total_stats["empty_labels"] += 1
                continue

            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as error:
                print(f"Cannot open {image_path.name}: {error}")
                total_stats["image_errors"] += 1
                continue

            for annotation_index, line in enumerate(lines):
                if not line.strip():
                    continue

                try:
                    class_id, coordinates = parse_annotation(line)

                    class_name = CLASS_MAPPING[class_id]

                    cropped = crop_orange(image, coordinates)

                    # Output folder
                    class_dir = OUTPUT_DIR / output_split / class_name
                    class_dir.mkdir(parents=True, exist_ok=True)

                    output_name = (
                        f"{image_path.stem}_"
                        f"{annotation_index}.jpg"
                    )

                    output_path = class_dir / output_name

                    cropped.save(output_path, quality=95)

                    total_stats[f"{output_split}_{class_name}"] += 1
                    total_stats["successful_crops"] += 1

                except Exception as error:
                    print(
                        f"Skipped {image_path.name}, "
                        f"annotation {annotation_index}: {error}"
                    )
                    total_stats["invalid_annotations"] += 1

            image.close()

        print(f"Finished {split.upper()}.")

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== CONVERSION SUMMARY ==========")

    for split in ["train", "validation", "test"]:
        print(f"\n{split.upper()}")

        for class_name in ["matang", "tidak_matang", "busuk"]:
            count = total_stats[f"{split}_{class_name}"]
            print(f"{class_name}: {count}")

    print("\nTotal successful crops:", total_stats["successful_crops"])
    print("Invalid annotations:", total_stats["invalid_annotations"])
    print("Empty label files:", total_stats["empty_labels"])
    print("Missing label files:", total_stats["missing_labels"])
    print("Image errors:", total_stats["image_errors"])

    print("\nOutput directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
