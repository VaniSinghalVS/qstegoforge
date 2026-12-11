"""
regenerate_wm_images.py — Regenerate all 150 watermarked images.
Does NOT touch results/results.json.
Saves to results/wm_{domain}_{mode}_{filename}.
Run from project root.
"""

import json
import os
import time
from src.embedder import embed_pipeline

MANIFEST_PATH   = "datasets/dataset_manifest.json"
OUTPUT_DIR      = "results"
EMBEDDING_MODES = [
    "classical_spatial",
    "classical_frequency",
    "quantum_spatial_statevector",
]

with open(MANIFEST_PATH, "r") as f:
    manifest = json.load(f)

total  = len(manifest) * len(EMBEDDING_MODES)
done   = 0
errors = []

print(f"Regenerating {total} watermarked images ({len(manifest)} images x {len(EMBEDDING_MODES)} modes)")
print(f"Output dir: {OUTPUT_DIR}\n")

for item in manifest:
    domain     = item["dataset"]
    filename   = item["filename"]
    image_path = os.path.join("datasets", domain, filename)

    if not os.path.exists(image_path):
        print(f"[MISSING] {image_path} — skipping")
        errors.append(image_path)
        continue

    for mode in EMBEDDING_MODES:
        output_path = os.path.join(OUTPUT_DIR, f"wm_{domain}_{mode}_{filename}")
        done += 1
        print(f"[{done}/{total}] {domain}/{filename} — {mode}")
        t0 = time.time()
        try:
            embed_pipeline(image_path, output_path, embedding_mode=mode)
            elapsed = time.time() - t0
            print(f"         -> saved: {output_path} ({elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"         -> ERROR after {elapsed:.1f}s: {e}")
            errors.append(f"{domain}/{filename} [{mode}]: {e}")

print(f"\n=== DONE ===")
print(f"Completed : {done}/{total}")
print(f"Errors    : {len(errors)}")
if errors:
    for e in errors:
        print(f"  {e}")