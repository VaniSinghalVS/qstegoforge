import json
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def main():
    results_path = "results/results.json"
    output_path = "results/psnr_ssim.json"
    
    with open(results_path, "r") as f:
        full_results = json.load(f)
        
    # Filter for no-attack runs to get unique (image_name, domain, embedding_mode) combinations
    clean_runs = [r for r in full_results if r["attack_type"] == "none"]
    
    psnr_ssim_results = []
    
    for run in clean_runs:
        image_name = run["image_name"]
        domain = run["domain"]
        embedding_mode = run["embedding_mode"]
        
        orig_path = os.path.join("datasets", domain, image_name)
        wm_path = os.path.join("results", f"wm_{domain}_{embedding_mode}_{image_name}")
        
        # Load as RGB to satisfy the channel_axis=2 requirement
        img_orig = cv2.imread(orig_path, cv2.IMREAD_COLOR)
        img_wm = cv2.imread(wm_path, cv2.IMREAD_COLOR)
        
        if img_orig is None or img_wm is None:
            print(f"Error loading images for {image_name} ({embedding_mode})")
            continue
            
        img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        img_wm = cv2.cvtColor(img_wm, cv2.COLOR_BGR2RGB)
        
        h_wm, w_wm, _ = img_wm.shape
        h_orig, w_orig, _ = img_orig.shape
        
        if (h_orig, w_orig) != (h_wm, w_wm):
            print(f"WARNING: shape mismatch for {image_name} ({embedding_mode}): "
                  f"orig={img_orig.shape}, wm={img_wm.shape} — cropping to min")
            min_h = min(h_orig, h_wm)
            min_w = min(w_orig, w_wm)
            img_orig = img_orig[:min_h, :min_w]
            img_wm   = img_wm[:min_h, :min_w]
            
        p_val = psnr(img_orig, img_wm, data_range=255)
        # Using channel_axis=2 as requested for RGB arrays
        s_val = ssim(img_orig, img_wm, channel_axis=2)
        
        psnr_ssim_results.append({
            "image_name": image_name,
            "domain": domain,
            "embedding_mode": embedding_mode,
            "psnr": p_val,
            "ssim": s_val
        })
        
    with open(output_path, "w") as f:
        json.dump(psnr_ssim_results, f, indent=2)
        
    # Compute summaries
    modes = set(r["embedding_mode"] for r in psnr_ssim_results)
    
    print("\n=== PSNR & SSIM SUMMARY ===")
    for mode in sorted(modes):
        mode_results = [r for r in psnr_ssim_results if r["embedding_mode"] == mode]
        
        psnrs = [r["psnr"] for r in mode_results]
        ssims = [r["ssim"] for r in mode_results]
        
        print(f"\nMode: {mode}")
        print(f"  PSNR: Mean = {np.mean(psnrs):.2f} dB, Min = {np.min(psnrs):.2f} dB")
        print(f"  SSIM: Mean = {np.mean(ssims):.4f}, Min = {np.min(ssims):.4f}")

    print(f"\nTotal entries written: {len(psnr_ssim_results)} (expected 150)")

if __name__ == "__main__":
    main()
