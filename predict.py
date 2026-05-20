
import argparse
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True)
parser.add_argument("--model", default="runs/train/smart_city_custom/weights/best.pt")
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()

if not Path(args.model).exists():
    print("Custom model not found. Falling back to yolo11s.pt")
    args.model = "yolo11s.pt"

model = YOLO(args.model)
model.predict(source=args.source, conf=args.conf, save=True)
