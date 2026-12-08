import os
from roboflow import Roboflow

def main():
    api_key = os.getenv("ROBOFLOW_API_KEY")

    if not api_key:
        raise ValueError(
            "ROBOFLOW_API_KEY belum diatur."
        )

    print("Menghubungkan ke Roboflow...")

    rf = Roboflow(api_key=api_key)

    print("Mengakses dataset Orange Ripeness...")

    project = rf.workspace(
        "rafis-workspace-9tp3d"
    ).project(
        "orange-ripeness"
    )

    print("Mengunduh dataset versi 1...")

    dataset = project.version(1).download("yolov8")

    print("\nDataset berhasil diunduh!")
    print("Lokasi:", dataset.location)
    print("Format: YOLOv8")

if __name__ == "__main__":
    main()
