from roboflow import Roboflow

rf = Roboflow(api_key="AWCWIMBjT28YBEfyTOtN")

project = rf.workspace("emote").project("jeruk-44u9a")
version = project.version(1)

dataset = version.download("yolov8")

print("\nDownload complete!")
print("Dataset location:", dataset.location)
