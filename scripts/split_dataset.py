
import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

parser = argparse.ArgumentParser()
parser.add_argument("--raw", required=True)
parser.add_argument("--out", default="dataset")
parser.add_argument("--train", type=float, default=0.70)
parser.add_argument("--val", type=float, default=0.20)
parser.add_argument("--test", type=float, default=0.10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

raw = Path(args.raw)
out = Path(args.out)
images_dir = raw / "images"
labels_dir = raw / "labels"

if not images_dir.exists() or not labels_dir.exists():
    raise FileNotFoundError("raw_dataset must contain images/ and labels/ folders")

images = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
random.seed(args.seed)
random.shuffle(images)

n = len(images)
n_train = int(n * args.train)
n_val = int(n * args.val)

splits = {
    "train": images[:n_train],
    "val": images[n_train:n_train+n_val],
    "test": images[n_train+n_val:],
}

for split, files in splits.items():
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for img in files:
        lbl = labels_dir / f"{img.stem}.txt"
        shutil.copy2(img, out / "images" / split / img.name)
        if lbl.exists():
            shutil.copy2(lbl, out / "labels" / split / lbl.name)
        else:
            (out / "labels" / split / f"{img.stem}.txt").write_text("")

print(f"Done. Total images: {n}")
for split, files in splits.items():
    print(split, len(files))
