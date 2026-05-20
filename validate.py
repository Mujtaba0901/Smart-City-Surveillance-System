
from pathlib import Path
from ultralytics import YOLO

MODEL = "runs/train/smart_city_custom/weights/best.pt"
DATA = "dataset/data.yaml"

if __name__ == "__main__":
    if not Path(MODEL).exists():
        raise FileNotFoundError("Train first. best.pt not found.")
    model = YOLO(MODEL)
    model.val(data=DATA)
