"""Composite helpers for Phase 3b diffusion inpainting evaluation."""

from __future__ import annotations

import numpy as np

IMG_SIZE = 256


def _validate_u8_gray(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr)
    if out.shape != (IMG_SIZE, IMG_SIZE) or out.dtype != np.uint8:
        raise ValueError(f"{name} must be ({IMG_SIZE}, {IMG_SIZE}) uint8, got {out.shape}/{out.dtype}")
    return out


def composite(watermarked: np.ndarray, raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return watermarked with masked pixels (mask > 0) replaced by raw; outside mask is byte-identical."""
    wm = _validate_u8_gray(watermarked, "watermarked")
    rw = _validate_u8_gray(raw, "raw")
    mk = _validate_u8_gray(mask, "mask")
    if not np.all((mk == 0) | (mk == 255)):
        raise ValueError("mask must contain only 0 and 255")

    out = wm.copy()
    region = mk == 255
    out[region] = rw[region]
    return out


def raw_only(raw: np.ndarray) -> np.ndarray:
    """Return whole-image re-rendered variant validated as (256, 256) uint8."""
    return _validate_u8_gray(raw, "raw").copy()

