import cv2
import numpy as np

def apply_jpeg_compression(img: np.ndarray, quality: int = 70) -> np.ndarray:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', img, encode_param)
    decimg = cv2.imdecode(encimg, 0)
    return decimg

def apply_gaussian_noise(img: np.ndarray, mean: float = 0, var: float = 0.01) -> np.ndarray:
    row, col = img.shape
    sigma = var**0.5 * 255
    gauss = np.random.normal(mean, sigma, (row, col))
    noisy = np.clip(img.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return noisy

def apply_rotation(img: np.ndarray, angle: float = 5.0) -> np.ndarray:
    row, col = img.shape
    M = cv2.getRotationMatrix2D((col/2, row/2), angle, 1)
    rotated = cv2.warpAffine(img, M, (col, row), borderMode=cv2.BORDER_REPLICATE)
    return rotated

def apply_tamper_crop(img: np.ndarray, crop_size: tuple = (32, 32)) -> np.ndarray:
    """Simulate malicious tampering by blacking out a region."""
    tampered = img.copy()
    h, w = img.shape
    cy, cx = h // 2, w // 2
    ch, cw = crop_size
    y0, y1 = max(0, cy - ch//2), min(h, cy + ch//2)
    x0, x1 = max(0, cx - cw//2), min(w, cx + cw//2)
    tampered[y0:y1, x0:x1] = 0
    return tampered

def apply_attack(img: np.ndarray, attack_name: str) -> np.ndarray:
    if attack_name == "none":
        return img.copy()
    elif attack_name == "jpeg":
        return apply_jpeg_compression(img, 70)
    elif attack_name == "noise":
        return apply_gaussian_noise(img, 0, 0.005)
    elif attack_name == "rotate":
        return apply_rotation(img, 5.0)
    elif attack_name == "crop":
        return apply_tamper_crop(img, (64, 64))
    else:
        raise ValueError(f"Unknown attack: {attack_name}")
