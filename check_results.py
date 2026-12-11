import json

try:
    with open('results/results.json', 'r') as f:
        data = json.load(f)
    images = set(x['image_name'] for x in data)
    print(f"Saved {len(data)} entries.")
    print(f"Images completed: {len(images)} / 50")
    print(f"Last image: {data[-1]['image_name']}")
except Exception as e:
    print(f"Error: {e}")
