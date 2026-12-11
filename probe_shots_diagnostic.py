"""
Diagnostic: for the quantum_spatial_shots_2048 probe, determine which patches
the mismatched payload bits fall in, and how many pixels in each patch received
zero measurement counts (i.e. stayed at the default value of 0).
"""
import os, sys, numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.embedder import embed_pipeline, select_embedding_positions
from src.verifier import verify_pipeline
from src.kyber_crypto import generate_position_seed

os.makedirs("data/input", exist_ok=True)
os.makedirs("data/watermarked", exist_ok=True)

# Same reproducible image as probe_baseline_256.py
np.random.seed(42)
img = np.random.randint(50, 200, (256, 256), dtype=np.uint8)
input_path = "data/input/probe256_input.png"
cv2.imwrite(input_path, img)

mode = "quantum_spatial_shots_2048"
wm_path = f"data/watermarked/probe256_{mode}.png"

metadata = embed_pipeline(input_path, wm_path, embedding_mode=mode)
results = verify_pipeline(wm_path, metadata, embedding_mode=mode)

exp = results['expected_payload']
ext = results['extracted_payload']
mismatches = np.where(exp != ext)[0]

print(f"\n{'='*60}")
print(f"MISMATCH ANALYSIS for {mode}")
print(f"{'='*60}")
print(f"Total mismatches: {len(mismatches)} out of {len(exp)}")
print(f"Mismatch bit indices: {mismatches.tolist()}")
print(f"detection_rate: {results['detection_rate']}")

# Map each mismatched bit index back to which patch(es) embed it
shared_secret = metadata.get("_shared_secret", None)
# We need to re-derive shared_secret from private key + ciphertext
from src.kyber_crypto import decrypt_watermark, generate_watermark_payload
shared_secret = decrypt_watermark(metadata["private_key"], metadata["ciphertext"])
payload = generate_watermark_payload(shared_secret)

n_patches_y, n_patches_x = metadata["patch_grid"]
n_patches = n_patches_y * n_patches_x
patch_size = 64

print(f"\nPatch grid: {n_patches_y}x{n_patches_x} = {n_patches} patches")
print(f"Payload length: {len(payload)} bits")
print(f"Each patch embeds 8 bits\n")

# For each mismatch, find which patches embed that bit index
for bit_idx in mismatches:
    patches_embedding_this_bit = []
    for patch_index in range(n_patches):
        start_idx = (patch_index * 8) % len(payload)
        end_idx = start_idx + 8
        # Check if bit_idx falls in [start_idx, end_idx)
        if end_idx <= len(payload):
            if start_idx <= bit_idx < end_idx:
                patches_embedding_this_bit.append(patch_index)
        else:
            # Wraps around
            if bit_idx >= start_idx or bit_idx < (end_idx - len(payload)):
                patches_embedding_this_bit.append(patch_index)
    print(f"  Bit {bit_idx}: expected={exp[bit_idx]}, extracted={ext[bit_idx]}, embedded by patches {patches_embedding_this_bit}")

# Now check how many pixels in the watermarked image are exactly 0
# (potential indicator of unmeasured basis states defaulting to 0)
wm_img = cv2.imread(wm_path, cv2.IMREAD_GRAYSCALE)
print(f"\n--- Zero-pixel analysis ---")
print(f"Total pixels in watermarked image: {wm_img.size}")
print(f"Pixels with value 0: {np.sum(wm_img == 0)}")

# Compare with original image
orig_img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
# The original was generated with randint(50, 200), so no pixel should be 0
print(f"Pixels with value 0 in original: {np.sum(orig_img == 0)}")

# Per-patch zero-pixel counts in watermarked image
print(f"\nPer-patch zero-pixel counts (watermarked):")
for py in range(n_patches_y):
    for px in range(n_patches_x):
        patch_index = py * n_patches_x + px
        y0, y1 = py * patch_size, (py + 1) * patch_size
        x0, x1 = px * patch_size, (px + 1) * patch_size
        patch = wm_img[y0:y1, x0:x1]
        zeros = np.sum(patch == 0)
        total = patch.size
        pct = zeros / total * 100
        print(f"  Patch {patch_index:2d} ({py},{px}): {zeros:4d}/{total} pixels are 0 ({pct:.1f}%)")

# Per-patch pixel value comparison (how many pixels differ from original?)
print(f"\nPer-patch pixel difference counts (watermarked vs original):")
for py in range(n_patches_y):
    for px in range(n_patches_x):
        patch_index = py * n_patches_x + px
        y0, y1 = py * patch_size, (py + 1) * patch_size
        x0, x1 = px * patch_size, (px + 1) * patch_size
        orig_patch = orig_img[y0:y1, x0:x1]
        wm_patch = wm_img[y0:y1, x0:x1]
        differs = np.sum(orig_patch != wm_patch)
        total = orig_patch.size
        print(f"  Patch {patch_index:2d}: {differs:4d}/{total} pixels differ from original ({differs/total*100:.1f}%)")
