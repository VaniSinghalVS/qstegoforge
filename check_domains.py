import json
from collections import Counter

r = json.load(open('results/results.json'))

# What domains exist and how many images per domain
domain_images = {}
for x in r:
    d = x.get('domain','')
    img = x.get('image_name','')
    if d not in domain_images:
        domain_images[d] = set()
    domain_images[d].add(img)

print("=== DOMAINS ===")
for d, imgs in sorted(domain_images.items()):
    print(f"  {d}: {len(imgs)} unique images -> {sorted(imgs)}")

print("\n=== WHAT'S MISSING FROM 50-IMAGE PLAN ===")
all_images = sorted(set(x.get('image_name','') for x in r))
print(f"Images present: {all_images}")
