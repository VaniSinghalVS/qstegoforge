"""Seeded tamper and benign-control generators for QStegoForge v2 benchmark."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _validate_gray_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 grayscale image, got shape={arr.shape}, dtype={arr.dtype}")
    return arr


def attack_blackout(img: np.ndarray, rng: np.random.Generator, side: int) -> tuple[np.ndarray, dict[str, Any]]:
    src = _validate_gray_u8(img)
    h, w = src.shape
    y0 = int(rng.integers(0, h - side + 1))
    x0 = int(rng.integers(0, w - side + 1))
    out = src.copy()
    out[y0 : y0 + side, x0 : x0 + side] = 0
    return out, {"family": "blackout", "side": int(side), "rect": [y0, y0 + side, x0, x0 + side]}


def _rects_disjoint(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> bool:
    y1a, y1b, x1a, x1b = r1
    y2a, y2b, x2a, x2b = r2
    return (y1b <= y2a) or (y2b <= y1a) or (x1b <= x2a) or (x2b <= x1a)


def attack_copy_move(img: np.ndarray, rng: np.random.Generator, side: int) -> tuple[np.ndarray, dict[str, Any]]:
    src = _validate_gray_u8(img)
    h, w = src.shape
    for _ in range(1000):
        sy0 = int(rng.integers(0, h - side + 1))
        sx0 = int(rng.integers(0, w - side + 1))
        dy0 = int(rng.integers(0, h - side + 1))
        dx0 = int(rng.integers(0, w - side + 1))
        s_rect = (sy0, sy0 + side, sx0, sx0 + side)
        d_rect = (dy0, dy0 + side, dx0, dx0 + side)
        if _rects_disjoint(s_rect, d_rect):
            out = src.copy()
            out[dy0 : dy0 + side, dx0 : dx0 + side] = src[sy0 : sy0 + side, sx0 : sx0 + side]
            return out, {
                "family": "copy_move",
                "side": int(side),
                "src_rect": list(s_rect),
                "dst_rect": list(d_rect),
            }
    raise RuntimeError(f"Failed to sample disjoint {side}x{side} rectangles for copy_move")


def attack_splice(
    img: np.ndarray,
    rng: np.random.Generator,
    side: int,
    donor_img: np.ndarray,
    donor_name: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    src = _validate_gray_u8(img)
    donor = _validate_gray_u8(donor_img)
    h, w = src.shape
    dh, dw = donor.shape
    sy0 = int(rng.integers(0, dh - side + 1))
    sx0 = int(rng.integers(0, dw - side + 1))
    dy0 = int(rng.integers(0, h - side + 1))
    dx0 = int(rng.integers(0, w - side + 1))
    out = src.copy()
    out[dy0 : dy0 + side, dx0 : dx0 + side] = donor[sy0 : sy0 + side, sx0 : sx0 + side]
    return out, {
        "family": "splice",
        "side": int(side),
        "donor": donor_name,
        "src_rect": [sy0, sy0 + side, sx0, sx0 + side],
        "dst_rect": [dy0, dy0 + side, dx0, dx0 + side],
    }


def attack_telea_inpaint(
    img: np.ndarray,
    rng: np.random.Generator,
    side: int | None = None,
    blob: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    src = _validate_gray_u8(img)
    h, w = src.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if blob:
        circles = []
        for _ in range(3):
            r = int(rng.integers(8, 17))
            cy = int(rng.integers(r, h - r + 1))
            cx = int(rng.integers(r, w - r + 1))
            cv2.circle(mask, (cx, cy), r, 255, -1)
            circles.append({"cx": cx, "cy": cy, "r": r})
        params: dict[str, Any] = {"family": "telea_inpaint", "shape": "blob", "circles": circles}
    else:
        if side is None:
            raise ValueError("side must be specified when blob=False")
        y0 = int(rng.integers(0, h - side + 1))
        x0 = int(rng.integers(0, w - side + 1))
        mask[y0 : y0 + side, x0 : x0 + side] = 255
        params = {"family": "telea_inpaint", "shape": "rect", "side": int(side), "rect": [y0, y0 + side, x0, x0 + side]}

    out = cv2.inpaint(src, mask, 3, cv2.INPAINT_TELEA)
    return np.asarray(out, dtype=np.uint8), params


def control_jpeg(img: np.ndarray, rng: np.random.Generator, quality: int) -> tuple[np.ndarray, dict[str, Any]]:
    _ = rng
    src = _validate_gray_u8(img)
    buf = io.BytesIO()
    Image.fromarray(src, mode="L").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as im:
        out = np.asarray(im.convert("L"), dtype=np.uint8)
    return out, {"family": "control_jpeg", "quality": int(quality)}


def control_gaussian_noise(
    img: np.ndarray, rng: np.random.Generator, sigma: float
) -> tuple[np.ndarray, dict[str, Any]]:
    src = _validate_gray_u8(img)
    noise = rng.normal(0.0, float(sigma), size=src.shape)
    out = np.clip(np.rint(src.astype(np.float64) + noise), 0, 255).astype(np.uint8)
    return out, {"family": "control_gaussian_noise", "sigma": float(sigma)}


def control_resize_bilinear(
    img: np.ndarray, rng: np.random.Generator, mid_size: int = 128
) -> tuple[np.ndarray, dict[str, Any]]:
    _ = rng
    src = _validate_gray_u8(img)
    h, w = src.shape
    pil_img = Image.fromarray(src, mode="L")
    down = pil_img.resize((int(mid_size), int(mid_size)), resample=Image.Resampling.BILINEAR)
    up = down.resize((w, h), resample=Image.Resampling.BILINEAR)
    return np.asarray(up, dtype=np.uint8), {"family": "control_resize_bilinear", "mid_size": int(mid_size)}


def control_lsb_noise(img: np.ndarray, rng: np.random.Generator, p: float) -> tuple[np.ndarray, dict[str, Any]]:
    src = _validate_gray_u8(img)
    flip_mask = rng.random(src.shape) < float(p)
    rand_bits = rng.integers(0, 2, size=src.shape, dtype=np.uint8)
    out = src.copy()
    out[flip_mask] = (out[flip_mask] & np.uint8(0xFE)) | rand_bits[flip_mask]
    return out, {"family": "control_lsb_noise", "p": float(p), "sites_perturbed": int(np.sum(flip_mask))}


def control_lsb_strip(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    _ = rng
    src = _validate_gray_u8(img)
    out = (src & np.uint8(0xFE)).astype(np.uint8)
    return out, {"family": "control_lsb_strip"}

