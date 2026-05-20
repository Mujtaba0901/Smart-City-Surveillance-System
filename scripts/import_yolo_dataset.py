import argparse
import shutil
import random
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def find_images_and_labels(root):
    image_files = []
    label_files = []

    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            image_files.append(p)

    for p in root.rglob("*.txt"):
        if p.name.lower() not in ["classes.txt", "obj.names"]:
            label_files.append(p)

    return image_files, label_files

def find_label_for_image(img, root):
    matches = list(root.rglob(img.stem + ".txt"))
    for m in matches:
        if m.name.lower() not in ["classes.txt", "obj.names"]:
            return m
    return None

def split_name_from_path(path):
    parts = [p.lower() for p in path.parts]
    if "train" in parts:
        return "train"
    if "valid" in parts or "val" in parts:
        return "val"
    if "test" in parts:
        return "test"
    return None

def guess_class_from_label_line(line, force_class):
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    if force_class is not None:
        parts[0] = str(force_class)
        return " ".join(parts[:5])

    old_id = int(float(parts[0]))

    # For mixed weapon datasets:
    # Usually class 0 is knife and class 1 is gun/weapon.
    # If your dataset is reversed, we can fix later.
    if old_id == 0:
        parts[0] = "1"  # knife
    else:
        parts[0] = "2"  # weapon

    return " ".join(parts[:5])

def import_dataset(src, out, prefix, force_class=None):
    src = Path(src).expanduser()
    out = Path(out)

    if not src.exists():
        raise FileNotFoundError(f"Source folder not found: {src}")

    images, labels = find_images_and_labels(src)
    print(f"Found images: {len(images)}")
    print(f"Found labels: {len(labels)}")

    paired = []
    for img in images:
        lbl = find_label_for_image(img, src)
        if lbl is not None:
            paired.append((img, lbl))

    print(f"Paired images with labels: {len(paired)}")

    if not paired:
        print("No labeled images found.")
        return

    random.seed(42)
    no_split = all(split_name_from_path(img) is None for img, _ in paired)

    if no_split:
        random.shuffle(paired)
        n = len(paired)
        train_end = int(n * 0.70)
        val_end = int(n * 0.90)
        split_pairs = {
            "train": paired[:train_end],
            "val": paired[train_end:val_end],
            "test": paired[val_end:],
        }
    else:
        split_pairs = {"train": [], "val": [], "test": []}
        for img, lbl in paired:
            split = split_name_from_path(img) or split_name_from_path(lbl) or "train"
            split_pairs[split].append((img, lbl))

    total = 0
    for split, items in split_pairs.items():
        out_img = out / "images" / split
        out_lbl = out / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        count = 0
        for img, lbl in items:
            new_lines = []
            for line in lbl.read_text(errors="ignore").splitlines():
                converted = guess_class_from_label_line(line, force_class)
                if converted:
                    new_lines.append(converted)

            if not new_lines:
                continue

            new_stem = f"{prefix}_{split}_{count:06d}"
            shutil.copy2(img, out_img / f"{new_stem}{img.suffix.lower()}")
            (out_lbl / f"{new_stem}.txt").write_text("\n".join(new_lines) + "\n")
            count += 1

        total += count
        print(f"{split}: imported {count}")

    print(f"Total imported: {total}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--force-class", type=int, default=None)
    parser.add_argument("--out", default="dataset")
    args = parser.parse_args()

    import_dataset(args.src, args.out, args.prefix, args.force_class)
