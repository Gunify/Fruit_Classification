
from pathlib import Path

label_dir = Path("jeruk-1/train/labels")

valid_ids = {0, 1, 2, 3, 4}
invalid_count = 0

for file in label_dir.glob("*.txt"):
    for line_number, line in enumerate(
        file.read_text().splitlines(), start=1
    ):
        parts = line.split()

        try:
            class_id = int(parts[0])
        except (ValueError, IndexError):
            print(f"\nINVALID: {file.name}, line {line_number}")
            print("Reason: Cannot read class ID")
            print("Content:", line)
            invalid_count += 1
            continue

        if class_id not in valid_ids:
            print(f"\nINVALID: {file.name}, line {line_number}")
            print("Reason: Unknown class ID")
            print("Content:", line)
            invalid_count += 1

        elif len(parts) != 5:
            print(f"\nINVALID: {file.name}, line {line_number}")
            print("Reason: Unexpected number of values:", len(parts))
            print("Content:", line)
            invalid_count += 1

print("\nTotal invalid lines:", invalid_count)
