import cv2
import numpy as np

# Load original as both color and grayscale
orig_color = cv2.imread("datasets/celeba/001.png", cv2.IMREAD_COLOR)
orig_gray  = cv2.imread("datasets/celeba/001.png", cv2.IMREAD_GRAYSCALE)

# Load watermarked as both
wm_color = cv2.imread("results/wm_classical_spatial_001.png", cv2.IMREAD_COLOR)
wm_gray  = cv2.imread("results/wm_classical_spatial_001.png", cv2.IMREAD_GRAYSCALE)

print(f"orig_color shape:  {orig_color.shape}")
print(f"orig_gray shape:   {orig_gray.shape}")
print(f"wm_color shape:    {wm_color.shape}")
print(f"wm_gray shape:     {wm_gray.shape}")

# Is the watermarked image actually grayscale saved as PNG?
# Check if all 3 channels are identical
print(f"\nwm_color channels identical: {np.array_equal(wm_color[:,:,0], wm_color[:,:,1]) and np.array_equal(wm_color[:,:,1], wm_color[:,:,2])}")
print(f"orig_color channels identical: {np.array_equal(orig_color[:,:,0], orig_color[:,:,1]) and np.array_equal(orig_color[:,:,1], orig_color[:,:,2])}")

# Compare grayscale orig vs grayscale wm
diff_gray = orig_gray.astype(int) - wm_gray.astype(int)
print(f"\nGrayscale diff — max: {diff_gray.max()}, min: {diff_gray.min()}, mean abs: {np.abs(diff_gray).mean():.4f}")

# Compare color orig channel 0 vs wm channel 0
diff_ch0 = orig_color[:,:,0].astype(int) - wm_color[:,:,0].astype(int)
print(f"Color ch0 diff   — max: {diff_ch0.max()}, min: {diff_ch0.min()}, mean abs: {np.abs(diff_ch0).mean():.4f}")
