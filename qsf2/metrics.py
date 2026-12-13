"""Ground-truth extraction, block/pixel localization metrics, and Wilson 95% CIs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from qsf2.crypto import BLOCK, IMG, block_sites

BLOCKS_PER_SIDE = IMG // BLOCK  # 16
Z_95 = 1.959963984540054


def pixel_ground_truth(wm: np.ndarray, attacked: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels where any bit-plane 1..7 changed."""
    if wm.shape != attacked.shape or wm.dtype != np.uint8 or attacked.dtype != np.uint8:
        raise ValueError(f"Shape/dtype mismatch: wm={wm.shape}/{wm.dtype}, attacked={attacked.shape}/{attacked.dtype}")
    return (wm >> 1) != (attacked >> 1)


def block_ground_truth(pixel_gt: np.ndarray) -> np.ndarray:
    """(16, 16) boolean mask of 16x16 blocks containing any bit-plane 1..7 change."""
    if pixel_gt.shape != (IMG, IMG):
        raise ValueError(f"Expected ({IMG}, {IMG}), got {pixel_gt.shape}")
    reshaped = pixel_gt.reshape(BLOCKS_PER_SIDE, BLOCK, BLOCKS_PER_SIDE, BLOCK)
    return np.any(reshaped, axis=(1, 3))


def expand_blocks_to_pixels(block_mask: np.ndarray) -> np.ndarray:
    """Expand (16, 16) block boolean mask to (256, 256) pixel boolean mask."""
    if block_mask.shape != (BLOCKS_PER_SIDE, BLOCKS_PER_SIDE):
        raise ValueError(f"Expected ({BLOCKS_PER_SIDE}, {BLOCKS_PER_SIDE}), got {block_mask.shape}")
    return np.repeat(np.repeat(block_mask.astype(bool), BLOCK, axis=0), BLOCK, axis=1)


def confusion_and_scores(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, Any]:
    """Compute TP, FP, FN, TN, precision, recall, F1, and IoU for two boolean masks."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }


def wilson_ci(k: int, n: int, z: float = Z_95) -> dict[str, float | int]:
    """Compute Wilson score 95% confidence interval for k successes in n trials."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k={k} must be in [0, {n}]")

    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))) / denom
    return {
        "k": int(k),
        "n": int(n),
        "rate": float(p_hat),
        "ci_low": 0.0 if k == 0 else float(max(0.0, center - half)),
        "ci_high": 1.0 if k == n else float(min(1.0, center + half)),
    }


def block_coords_list(mask: np.ndarray) -> list[list[int]]:
    ys, xs = np.where(mask)
    return sorted([int(y), int(x)] for y, x in zip(ys, xs))


def pixel_changed_any(wm: np.ndarray, attacked: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels where any value changed (including bit-plane 0 only)."""
    if wm.shape != attacked.shape or wm.dtype != np.uint8 or attacked.dtype != np.uint8:
        raise ValueError(f"Shape/dtype mismatch: wm={wm.shape}/{wm.dtype}, attacked={attacked.shape}/{attacked.dtype}")
    return wm != attacked


def lsb_only_miss_stats(tamper_map: np.ndarray, gt_pixel: np.ndarray) -> dict[str, int]:
    """Count blocks in GT_pixel that were not flagged by tamper_map."""
    pred = np.asarray(tamper_map, dtype=bool)
    gt = np.asarray(gt_pixel, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")
    return {
        "lsb_only_miss_count": int(np.sum(gt & ~pred)),
        "gt_pixel_blocks": int(np.sum(gt)),
    }


def classify_extra_flags(
    tamper_map: np.ndarray,
    gt_content: np.ndarray,
    pixel_gt_any: np.ndarray,
    K: bytes,
) -> dict[str, Any]:
    """Classify flagged blocks outside GT_content into:
    (i) contains >=1 changed pixel and >=1 changed pixel is a payload site;
    (ii) contains >=1 changed pixel, none at a payload site;
    (iii) contains no changed pixel at all (true false positive).
    """
    pred = np.asarray(tamper_map, dtype=bool)
    gt_c = np.asarray(gt_content, dtype=bool)
    px_any = np.asarray(pixel_gt_any, dtype=bool)
    extra_ys, extra_xs = np.where(pred & ~gt_c)

    class_i = 0
    class_ii = 0
    class_iii = 0
    class_iii_blocks: list[list[int]] = []

    for by_np, bx_np in zip(extra_ys, extra_xs):
        by, bx = int(by_np), int(bx_np)
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
        blk_changed = px_any[y0:y1, x0:x1]
        if not np.any(blk_changed):
            class_iii += 1
            class_iii_blocks.append([by, bx])
            continue
        b = by * BLOCKS_PER_SIDE + bx
        sites = block_sites(K, b)
        hit_site = any(bool(blk_changed[divmod(int(site), BLOCK)]) for site in sites)
        if hit_site:
            class_i += 1
        else:
            class_ii += 1

    return {
        "class_i": class_i,
        "class_ii": class_ii,
        "class_iii": class_iii,
        "class_iii_blocks": class_iii_blocks,
    }


def resolution_bound_iou(pixel_gt: np.ndarray, gt_block: np.ndarray | None = None) -> float:
    """Maximum pixel IoU achievable by a 16x16 block-granular detector on pixel_gt."""
    px = np.asarray(pixel_gt, dtype=bool)
    blk = block_ground_truth(px) if gt_block is None else np.asarray(gt_block, dtype=bool)
    cover = expand_blocks_to_pixels(blk)
    denom = int(np.sum(cover))
    if denom == 0:
        return 0.0
    inter = int(np.sum(px & cover))
    return float(inter / denom)

