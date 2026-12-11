"""
probe_roundtrip.py — Isolated round-trip test (NO attack applied).
Tests whether embed → verify recovers the payload cleanly.
Prints detection_rate, hash_match, tamper_pixels for each mode.
"""
import os, sys, json, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.embedder import embed_pipeline
from src.verifier import verify_pipeline

os.makedirs("data/input", exist_ok=True)
os.makedirs("data/watermarked", exist_ok=True)

# Reproducible 64x64 grey image (small → statevector is fast)
np.random.seed(42)
img = np.random.randint(50, 200, (64, 64), dtype=np.uint8)
input_path = "data/input/probe_input.png"
cv2.imwrite(input_path, img)

MODES = [
    "classical_spatial",
    "quantum_spatial_statevector",
]

for mode in MODES:
    print(f"\n{'='*60}")
    print(f"MODE: {mode}")
    print(f"{'='*60}")

    wm_path = f"data/watermarked/probe_{mode}.png"

    t0 = time.time()
    metadata = embed_pipeline(input_path, wm_path, embedding_mode=mode)
    embed_time = time.time() - t0
    print(f"Embed time : {embed_time:.2f}s")

    # Verify on watermarked image directly — NO attack
    t0 = time.time()
    results = verify_pipeline(wm_path, metadata, embedding_mode=mode)
    verify_time = time.time() - t0
    print(f"Verify time: {verify_time:.2f}s")

    print(f"\n--- Results ---")
    print(f"  detection_rate : {results['detection_rate']}")
    print(f"  hash_match     : {results['hash_match']}")
    print(f"  tamper_pixels  : {results['tamper_pixels']}")
    print(f"  is_authentic   : {results['is_authentic']}")

    # Per-bit comparison (show first 64 bits)
    exp = np.frombuffer(repr(results.get('expected_payload', '')).encode(), dtype=np.uint8)
    ext = np.frombuffer(repr(results.get('extracted_payload', '')).encode(), dtype=np.uint8)
    print(f"\n  expected_payload  : {results.get('expected_payload','N/A')}")
    print(f"  extracted_payload : {results.get('extracted_payload','N/A')}")

print("\nProbe complete.")
