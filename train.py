
from pathlib import Path
from ultralytics import YOLO

DATA = "dataset/data.yaml"
BASE_MODEL = "yolo11s.pt"
EPOCHS = 30
IMGSZ = 640
BATCH = 2

if __name__ == "__main__":
    if not Path(DATA).exists():
        raise FileNotFoundError(f"{DATA} not found")

    model = YOLO(BASE_MODEL)
    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        patience=25,
        project="runs/train",
        name="smart_city_custom",
        exist_ok=True,
    )
    print("Training completed.")
    print("Best model path: runs/train/smart_city_custom/weights/best.pt")
