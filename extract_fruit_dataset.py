
import zipfile
import random
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

ZIP_PATH = Path(r"C:\Users\USER\Downloads\archive.zip")

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "fruit_recognition"
)

TRAIN_LIMIT = 475
VALIDATION_LIMIT = 157

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Dataset locations inside the ZIP
ORIGINAL_PREFIX = (
    "fruits-360_original-size/"
    "fruits-360-original-size"
)

SMALL_PREFIX = (
    "fruits-360_100x100/"
    "fruits-360"
)

# Source folders mapped to model classes
FRUIT_FOLDERS = {
    "avocado": [
        "Avocado Black 1",
        "Avocado Black 2",
        "Avocado Green 1",
    ],

    "orange": [
        "Orange 2",
        "Orange 3",
        "Orange 4",
        "Orange 5",
    ],

    "watermelon": [
        "Watermelon 1",
    ],
}


def find_images(archive, prefix, split, folders):
    """Find images in the specified source folders."""

    results = []

    for folder in folders:
        directory = f"{prefix}/{split}/{folder}/"

        matches = [
            name for name in archive.namelist()
            if name.startswith(directory)
            and Path(name).suffix.lower() in IMAGE_EXTENSIONS
        ]

        results.extend(matches)

    return sorted(results)


def select_images(files, amount, seed):
    """Select a reproducible random sample."""

    if len(files) < amount:
        raise ValueError(
            f"Not enough images! Found {len(files)}, "
            f"but need {amount}."
        )

    rng = random.Random(seed)

    return rng.sample(files, amount)


def extract_images(archive, files, fruit, split):
    """Extract selected images into the output folder."""

    destination = OUTPUT_DIR / split / fruit
    destination.mkdir(parents=True, exist_ok=True)

    for index, filename in enumerate(files):

        source_folder = Path(filename).parent.name
        original_name = Path(filename).name

        output_name = (
            f"{source_folder.replace(' ', '_')}_"
            f"{index:04d}_"
            f"{original_name}"
        )

        output_path = destination / output_name

        with archive.open(filename) as source:
            with output_path.open("wb") as target:
                target.write(source.read())

    return len(files)


def main():

    if not ZIP_PATH.exists():
        print("ERROR: ZIP file not found:")
        print(ZIP_PATH)
        return

    # Avoid accidentally mixing old and new datasets.
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        print("ERROR: Output directory is not empty:")
        print(OUTPUT_DIR)
        print("Rename or move the existing fruit_recognition folder")
        print("before running this script again.")
        return

    print("Opening ZIP archive...")

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        # Verify all required folders before extraction.
        for fruit, folders in FRUIT_FOLDERS.items():

            source_prefix = (
                SMALL_PREFIX if fruit == "watermelon"
                else ORIGINAL_PREFIX
            )

            source_splits = (
                ("Training", "Test") if fruit == "watermelon"
                else ("Training", "Validation")
            )

            for split in source_splits:
                found = find_images(
                    archive,
                    source_prefix,
                    split,
                    folders
                )

                required = (
                    TRAIN_LIMIT if split == "Training"
                    else VALIDATION_LIMIT
                )

                if len(found) < required:
                    raise ValueError(
                        f"{fruit}/{split}: found {len(found)}, "
                        f"need {required}."
                    )

        print("\nAll source folders verified.")

        summary = {}

        # Process each fruit.
        for fruit, folders in FRUIT_FOLDERS.items():

            print(f"\nProcessing {fruit}...")

            source_prefix = (
                SMALL_PREFIX if fruit == "watermelon"
                else ORIGINAL_PREFIX
            )

            validation_source = (
                "Test" if fruit == "watermelon"
                else "Validation"
            )

            train_files = find_images(
                archive,
                source_prefix,
                "Training",
                folders
            )

            validation_files = find_images(
                archive,
                source_prefix,
                validation_source,
                folders
            )

            # Select reproducible random samples.
            selected_train = select_images(
                train_files,
                TRAIN_LIMIT,
                RANDOM_SEED
            )

            selected_validation = select_images(
                validation_files,
                VALIDATION_LIMIT,
                RANDOM_SEED + 1
            )

            train_count = extract_images(
                archive,
                selected_train,
                fruit,
                "train"
            )

            validation_count = extract_images(
                archive,
                selected_validation,
                fruit,
                "validation"
            )

            summary[fruit] = (
                train_count,
                validation_count
            )

            print(f"  Training: {train_count}")
            print(f"  Validation: {validation_count}")

    print("\n========== EXTRACTION COMPLETE ==========")

    for fruit, counts in summary.items():
        print(
            f"{fruit}: "
            f"{counts[0]} training, "
            f"{counts[1]} validation"
        )

    print("\nTotal images:", sum(
        train + validation
        for train, validation in summary.values()
    ))

    print("\nSaved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
