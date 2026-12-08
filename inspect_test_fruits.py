
from pathlib import Path
from collections import Counter
import yaml

DATASET_DIR = Path("Fruits-1")

with open(DATASET_DIR / "data.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

names = config["names"]

if isinstance(names, dict):
    names = [names[i] if i in names else names[str(i)] for i in range(len(names))]

print("DATASET CLASSES:")
for i, name in enumerate(names):
    print(f"{i}: {name}")

for split in ["train", "valid", "test"]:
    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    if not image_dir.exists():
        continue

    images = list(image_dir.glob("*"))
    counts = Counter()
    empty = 0
    missing = 0

    for image in images:
        if image.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp"
        }:
            continue

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            missing += 1
            continue

        lines = [
            line.strip()
            for line in label.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if not lines:
            empty += 1

        for line in lines:
            class_id = int(line.split()[0])
            counts[names[class_id]] += 1

    print(f"\n{split.upper()}")
    print("Images:", len([
        p for p in images
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]))
    print("Annotations:", sum(counts.values()))
    print("Empty labels:", empty)
    print("Missing labels:", missing)

    for fruit, count in counts.items():
        print(f"{fruit}: {count}")
