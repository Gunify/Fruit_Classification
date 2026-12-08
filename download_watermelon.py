import os
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise ValueError("ROBOFLOW_API_KEY environment variable is not set.")

rf = Roboflow(api_key=api_key)

project = rf.workspace("saysayroboflow").project(
    "watermelon-ripe-semiripe-unripe"
)

dataset = project.version(6).download("yolov8")

print("\nWatermelon dataset downloaded successfully!")
print("Dataset location:", dataset.location)
