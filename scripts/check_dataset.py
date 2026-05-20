
from pathlib import Path

DATASET = Path("dataset")
for split in ["train", "val", "test"]:
    images = list((DATASET / "images" / split).glob("*"))
    labels = list((DATASET / "labels" / split).glob("*.txt"))
    print(f"{split}: images={len(images)}, labels={len(labels)}")

print("\nClasses:")
print((DATASET / "data.yaml").read_text())
