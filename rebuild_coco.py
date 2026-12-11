import json
import random
from pathlib import Path
from PIL import Image

ROOT = Path(r"D:\VIT\DWS project\qstegoforge")

COCO_DIR = ROOT / r"raw_datasets\coco\val2017"
ANNOTATIONS = ROOT / r"raw_datasets\coco\annotations\instances_val2017.json"

OUTPUT = ROOT / r"datasets\coco"
OUTPUT.mkdir(exist_ok=True)

# Clear existing files
for f in OUTPUT.glob("*.png"):
    f.unlink()

with open(ANNOTATIONS, "r") as f:
    data = json.load(f)

# Find category id for 'person'
person_id = None
for cat in data["categories"]:
    if cat["name"] == "person":
        person_id = cat["id"]
        break

# Images containing persons
person_images = set()

for ann in data["annotations"]:
    if ann["category_id"] == person_id:
        person_images.add(ann["image_id"])

# Images without persons
valid_images = []

for img in data["images"]:
    if img["id"] not in person_images:
        valid_images.append(img)

print("Images without persons:", len(valid_images))

random.seed(43)
selected = random.sample(valid_images, 20)

for idx, img in enumerate(selected, start=1):

    filename = img["file_name"]

    image_path = COCO_DIR / filename

    im = Image.open(image_path)

    im = im.convert("L")
    im = im.resize((256, 256))

    im.save(
        OUTPUT / f"{idx:03d}.png"
    )

print("Done.")