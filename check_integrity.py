import json
from collections import Counter
import statistics

r = json.load(open('results/results.json'))

print("=== SCHEMA ===")
print("Keys:", list(r[0].keys()))
print("Sample entry:", r[0])

print("\n=== IMAGE COUNTS ===")
image_counts = Counter(x.get('image_name', '') for x in r)
print(f"Unique images: {len(image_counts)}")
entry_counts = Counter(image_counts.values())
print(f"Entry counts per image: {dict(entry_counts)}")

print("\n=== DEDUP CHECK ===")
first_image = sorted(image_counts.keys())[0]
first_entries = [x for x in r if x.get('image_name') == first_image]
print(f"Entries for {first_image}: {len(first_entries)}")
modes_seen = [(x.get('embedding_mode'), x.get('attack_type'), x.get('detection_rate')) for x in first_entries]
print("Mode/attack/detection_rate tuples:")
for t in modes_seen:
    print(" ", t)
