import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.embedder import embed_pipeline
from src.verifier import verify_pipeline
from src.attacker import apply_attack
import cv2
import numpy as np

def run_smoke_test():
    print("Starting End-to-End Smoke Test...")
    
    os.makedirs("data/input", exist_ok=True)
    os.makedirs("data/watermarked", exist_ok=True)
    os.makedirs("data/attacked", exist_ok=True)
    
    test_img_path = "data/input/smoke_test.png"
    img = np.random.randint(50, 200, (256, 256), dtype=np.uint8)
    cv2.imwrite(test_img_path, img)
    
    watermarked_path = "data/watermarked/smoke_test_wm.png"
    
    # Use a fast classical spatial mode for the smoke test
    start_embed = time.time()
    metadata = embed_pipeline(test_img_path, watermarked_path, embedding_mode="classical_spatial")
    print(f"Embedding took {time.time() - start_embed:.2f}s")
    
    # Simulate an attack
    wm_img = cv2.imread(watermarked_path, cv2.IMREAD_GRAYSCALE)
    attacked_img = apply_attack(wm_img, "jpeg")
    
    attacked_path = "data/attacked/smoke_test_attacked.png"
    cv2.imwrite(attacked_path, attacked_img)
    
    # Verify
    start_verify = time.time()
    results = verify_pipeline(attacked_path, metadata, embedding_mode="classical_spatial")
    print(f"Verification took {time.time() - start_verify:.2f}s")
    
    print("\nSmoke Test Results:")
    print(json.dumps(results, indent=2, default=str))
    
    if results["detection_rate"] > 0.0:
        print("\nSmoke test COMPLETED successfully. The pipeline works.")
    else:
        print("\nSmoke test FAILED.")

if __name__ == "__main__":
    run_smoke_test()
