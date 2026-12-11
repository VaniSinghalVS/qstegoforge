import os
import json
import random
from pathlib import Path
from PIL import Image

ROOT = Path(r"D:\VIT\DWS project\qstegoforge")

CELEBA_DIR = ROOT / r"raw_datasets\celeba\celeba_hq_256"
COCO_DIR = ROOT / r"raw_datasets\coco\val2017"
IAM_DIR = ROOT / r"raw_datasets\iam\iam_words"

OUTPUT = ROOT / "datasets"

OUTPUT.mkdir(exist_ok=True)

for folder in ["celeba", "coco", "documents"]:
    (OUTPUT / folder).mkdir(exist_ok=True)

manifest = []

def process_images(source_dir, target_dir, count, seed, dataset_name):
    images = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif"]:
        images.extend(source_dir.rglob(ext))

    random.seed(seed)
    selected = random.sample(images, count)

    for idx, img_path in enumerate(selected, start=1):
        img = Image.open(img_path)

        img = img.convert("L")
        img = img.resize((256, 256))

        filename = f"{idx:03d}.png"

        img.save(target_dir / filename)

        manifest.append({
            "dataset": dataset_name,
            "filename": filename,
            "source_file": img_path.name,
            "width": 256,
            "height": 256,
            "mode": "grayscale",
            "format": "png"
        })

print("Processing CelebA...")
process_images(
    CELEBA_DIR,
    OUTPUT / "celeba",
    20,
    42,
    "celeba"
)

print("Processing COCO...")
process_images(
    COCO_DIR,
    OUTPUT / "coco",
    20,
    43,
    "coco"
)

print("Processing IAM...")
process_images(
    IAM_DIR,
    OUTPUT / "documents",
    10,
    44,
    "documents"
)

with open(
    OUTPUT / "dataset_manifest.json",
    "w"
) as f:
    json.dump(manifest, f, indent=4)

print("Done!")