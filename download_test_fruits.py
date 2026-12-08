
import os
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise ValueError("ROBOFLOW_API_KEY environment variable is not set.")

rf = Roboflow(api_key=api_key)

project = rf.workspace("new-workspace-l2zmr").project("fruits-ma4dr")

dataset = project.version(1).download("yolov8")

print("\nTest fruit dataset downloaded!")
print("Location:", dataset.location)
