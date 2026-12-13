"""Phase 5b: Full sweep over s in {8, 16, 32} and d in {8, 16, 24, 32}."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from phase3a_1.run_phase3a_1 import (
    LOCALIZED_CONDITIONS,
    MASTER_SEED as P3A1_SEED,
    _derived_seed,
    _run_localized_attack,
)
from phase3b.composite import composite
from phase4b.run_diffusion import EMBED_SEEDS, MANIFEST_DEFAULT, verify_and_load_manifest
from qsf2.crypto import IMG, sig_keygen
from qsf2.metrics import confusion_and_scores, pixel_changed_any, wilson_ci
from qsf2.sweep import embed_sweep, sites_to_mask_s, sweep_config, sweep_sites, verify_sweep

MASTER_SEED = 6300
S_VALUES = (8, 16, 32)
D_VALUES = (8, 16, 24, 32)
N_ATTACK_REPEATS = 5
N_CLEAN_SEEDS = 4  # 50 * 4 = 200 clean verifications/config
N_HASH_TRIALS = 1_000_000
N_E2E_MISS_TRIALS = 5_000


def _summarize(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _pixel_resolution_bound(gt_px: np.ndarray, s: int) -> float:
    bps = IMG // s
    blk = np.any(gt_px.reshape(bps, s, bps, s), axis=(1, 3))
    cover = np.repeat(np.repeat(blk, s, axis=0), s, axis=1)
    denom = int(np.sum(cover))
    return float(np.sum(gt_px) / denom) if denom > 0 else 0.0


def main() -> None:
    verify_locked.verify_locked()

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50
    imgs = [np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8) for e in entries]

    diff_edits = verify_and_load_manifest(MANIFEST_DEFAULT, REPO_ROOT)
    by_image_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in diff_edits:
        by_image_diff[e["image"]].append(e)

    pk, sk = sig_keygen(seed=MASTER_SEED + 1)

    configs_out: dict[str, Any] = {}
    for s in S_VALUES:
        for d in D_VALUES:
            cfg = sweep_config(s, d)
            key = f"s{s}_d{d}"
            t_cfg = time.perf_counter()

            # (a) Capacity + PSNR/SSIM + clean 200 verifications + primary watermarks
            psnrs: list[float] = []
            ssims: list[float] = []
            embed_ms: list[float] = []
            verify_ms: list[float] = []
            clean_fp = 0
            primary_wms: list[np.ndarray] = []

            for i, img in enumerate(imgs):
                for k in range(N_CLEAN_SEEDS):
                    seed_ik = MASTER_SEED + k * 100 + i
                    t0 = time.perf_counter()
                    er = embed_sweep(img, s, d, sk, seed=seed_ik)
                    t_emb = (time.perf_counter() - t0) * 1000.0
                    wm = er["watermarked"]

                    t1 = time.perf_counter()
                    vr = verify_sweep(wm, s, d, pk)
                    t_ver = (time.perf_counter() - t1) * 1000.0

                    if not vr["authentic_strict"]:
                        clean_fp += 1
                    if k == 0:
                        primary_wms.append(wm)
                        psnrs.append(float(peak_signal_noise_ratio(img, wm, data_range=255)))
                        ssims.append(float(structural_similarity(img, wm, data_range=255)))
                        embed_ms.append(t_emb)
                        verify_ms.append(t_ver)

            capacity_res = {
                "s": s,
                "d": d,
                "n_blocks": cfg["n_blocks"],
                "sites_per_block": cfg["sites_per_block"],
                "total_bits": cfg["bits_used"],
                "fraction_pixels_carrying_data": float(cfg["bits_used"] / (IMG * IMG)),
                "psnr": _summarize(psnrs),
                "ssim": _summarize(ssims),
                "embed_ms": _summarize(embed_ms),
                "verify_ms": _summarize(verify_ms),
            }

            # (b) Localized attacks: 50 x 14 x 5 = 3500 cases
            det_k = 0
            fa_k = 0
            nonempty_n = 0
            px_p: list[float] = []
            px_r: list[float] = []
            px_f1: list[float] = []
            px_iou: list[float] = []
            px_bound: list[float] = []

            for i in range(50):
                wm = primary_wms[i]
                for family, size_label in LOCALIZED_CONDITIONS:
                    for rep in range(N_ATTACK_REPEATS):
                        atk_seed = _derived_seed(P3A1_SEED, i, family, size_label, rep)
                        donor_idx = (i + 1 + rep) % 50
                        atk_img, _ = _run_localized_attack(
                            wm, family, size_label, np.random.default_rng(atk_seed), imgs[donor_idx], entries[donor_idx]["rel_path"]
                        )
                        vr = verify_sweep(atk_img, s, d, pk)
                        gt_px = pixel_changed_any(wm, atk_img)
                        if np.any(gt_px):
                            nonempty_n += 1
                            if not vr["authentic_strict"]:
                                det_k += 1
                            else:
                                fa_k += 1
                            sc = confusion_and_scores(vr["flagged_pixel_mask"], gt_px)
                            px_p.append(sc["precision"])
                            px_r.append(sc["recall"])
                            px_f1.append(sc["f1"])
                            px_iou.append(sc["iou"])
                            px_bound.append(_pixel_resolution_bound(gt_px, s))

            localization_res = {
                "clean_fp": wilson_ci(clean_fp, 50 * N_CLEAN_SEEDS),
                "n_cases_total": 50 * len(LOCALIZED_CONDITIONS) * N_ATTACK_REPEATS,
                "n_nonempty_gt_pixel": nonempty_n,
                "detection_rate": wilson_ci(det_k, nonempty_n),
                "false_accept_rate": wilson_ci(fa_k, nonempty_n),
                "mean_pixel_precision": float(np.mean(px_p)),
                "mean_pixel_recall": float(np.mean(px_r)),
                "mean_pixel_f1": float(np.mean(px_f1)),
                "mean_pixel_iou": float(np.mean(px_iou)),
                "mean_resolution_bound_iou": float(np.mean(px_bound)),
            }

            # (c) Composited diffusion edits (40 edits x 3 seeds = 120 evals)
            d_det = 0
            d_n = 0
            d_f1: list[float] = []
            d_iou: list[float] = []
            d_bound: list[float] = []
            for img_rel, img_edits in by_image_diff.items():
                orig = img_edits[0]["orig_arr"]
                for seed in EMBED_SEEDS:
                    wm = embed_sweep(orig, s, d, sk, seed=seed)["watermarked"]
                    for e in img_edits:
                        comp = composite(wm, e["raw_arr"], e["mask_arr"])
                        vr = verify_sweep(comp, s, d, pk)
                        gt_px = pixel_changed_any(wm, comp)
                        d_n += 1
                        if not vr["authentic_strict"]:
                            d_det += 1
                        sc = confusion_and_scores(vr["flagged_pixel_mask"], gt_px)
                        d_f1.append(sc["f1"])
                        d_iou.append(sc["iou"])
                        d_bound.append(_pixel_resolution_bound(gt_px, s))

            diffusion_res = {
                "n_evals": d_n,
                "detection_rate": wilson_ci(d_det, d_n),
                "mean_pixel_f1": float(np.mean(d_f1)),
                "mean_pixel_iou": float(np.mean(d_iou)),
                "mean_resolution_bound_iou": float(np.mean(d_bound)),
            }

            configs_out[key] = {
                "capacity": capacity_res,
                "localization": localization_res,
                "diffusion_composited": diffusion_res,
            }
            print(
                f"[{key}] elapsed={time.perf_counter() - t_cfg:.1f}s | PSNR={capacity_res['psnr']['mean']:.2f} "
                f"det={localization_res['detection_rate']['rate']:.4f} pxIoU={localization_res['mean_pixel_iou']:.4f} "
                f"bound={localization_res['mean_resolution_bound_iou']:.4f} diff_IoU={diffusion_res['mean_pixel_iou']:.4f}",
                flush=True,
            )

    # (d) Hash-collision test: 1,000,000 single-pixel changes per d in {8, 16, 24, 32}
    hash_collisions: dict[str, Any] = {}
    for d in D_VALUES:
        d_bytes = d // 8
        sites = sweep_sites(16, d)
        site_mask = sites_to_mask_s(sites, 16)
        non_site_per_block = [
            [off for off in range(256) if off not in set(sites[b])] for b in range(256)
        ]

        # Precompute canonical M-blocks and d-byte digests for all 50 images
        m_blocks: list[list[bytearray]] = []
        orig_digests: list[list[bytes]] = []
        for img in imgs:
            m = img.copy()
            m[site_mask] &= np.uint8(0xFE)
            blks_i: list[bytearray] = []
            digs_i: list[bytes] = []
            for b in range(256):
                by, bx = divmod(b, 16)
                blk_bytes = np.ascontiguousarray(m[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16], dtype=np.uint8).tobytes()
                blks_i.append(bytearray(blk_bytes))
                digs_i.append(hashlib.sha3_256(b"QSF2-block" + b.to_bytes(2, "big") + blk_bytes).digest()[:d_bytes])
            m_blocks.append(blks_i)
            orig_digests.append(digs_i)

        rng = np.random.default_rng(MASTER_SEED + 500 + d)
        img_idxs = rng.integers(0, 50, size=N_HASH_TRIALS)
        blk_idxs = rng.integers(0, 256, size=N_HASH_TRIALS)
        # Non-site count is 256 - sites_per_block (same for all blocks)
        n_non = len(non_site_per_block[0])
        pos_picks = rng.integers(0, n_non, size=N_HASH_TRIALS)
        delta_picks = rng.integers(1, 256, size=N_HASH_TRIALS)

        collisions = 0
        prefixes = [b"QSF2-block" + b.to_bytes(2, "big") for b in range(256)]
        sha3_256 = hashlib.sha3_256
        for t in range(N_HASH_TRIALS):
            ii = int(img_idxs[t])
            bb = int(blk_idxs[t])
            off = non_site_per_block[bb][int(pos_picks[t])]
            blk = m_blocks[ii][bb]
            old_v = blk[off]
            blk[off] = (old_v + int(delta_picks[t])) & 0xFF
            new_d = sha3_256(prefixes[bb] + blk).digest()[:d_bytes]
            blk[off] = old_v
            if new_d == orig_digests[ii][bb]:
                collisions += 1

        hash_collisions[f"d{d}"] = {
            "d": d,
            "trials": N_HASH_TRIALS,
            "collisions": collisions,
            "expected_rate": float(2.0 ** (-d)),
            "wilson_95": wilson_ci(collisions, N_HASH_TRIALS),
        }
        print(
            f"[HASH_COLLISION d={d:2d}] {collisions}/{N_HASH_TRIALS} rate={collisions/N_HASH_TRIALS:.6e} exp={2.0**(-d):.6e}",
            flush=True,
        )

    # (e) End-to-end misses for (16, 8) and (16, 16): 5,000 single non-site pixel changes each
    e2e_misses: dict[str, Any] = {}
    for d in (8, 16):
        sites = sweep_sites(16, d)
        non_site_per_block = [
            [off for off in range(256) if off not in set(sites[b])] for b in range(256)
        ]
        wms = [embed_sweep(imgs[i], 16, d, sk, seed=MASTER_SEED + 700 + i)["watermarked"] for i in range(50)]

        rng = np.random.default_rng(MASTER_SEED + 800 + d)
        img_idxs = rng.integers(0, 50, size=N_E2E_MISS_TRIALS)
        blk_idxs = rng.integers(0, 256, size=N_E2E_MISS_TRIALS)
        pos_picks = rng.integers(0, len(non_site_per_block[0]), size=N_E2E_MISS_TRIALS)
        delta_picks = rng.integers(1, 256, size=N_E2E_MISS_TRIALS)

        misses = 0
        for t in range(N_E2E_MISS_TRIALS):
            ii = int(img_idxs[t])
            bb = int(blk_idxs[t])
            off = non_site_per_block[bb][int(pos_picks[t])]
            by, bx = divmod(bb, 16)
            r, c = divmod(off, 16)
            y, x = by * 16 + r, bx * 16 + c
            cand = wms[ii].copy()
            cand[y, x] = np.uint8((int(cand[y, x]) + int(delta_picks[t])) & 0xFF)
            if verify_sweep(cand, 16, d, pk)["authentic_strict"]:
                misses += 1

        e2e_misses[f"s16_d{d}"] = {
            "s": 16,
            "d": d,
            "trials": N_E2E_MISS_TRIALS,
            "misses": misses,
            "expected_rate": float(2.0 ** (-d)),
            "wilson_95": wilson_ci(misses, N_E2E_MISS_TRIALS),
        }
        print(
            f"[E2E_MISS s=16 d={d:2d}] {misses}/{N_E2E_MISS_TRIALS} rate={misses/N_E2E_MISS_TRIALS:.6e} exp={2.0**(-d):.6e}",
            flush=True,
        )

    doc = {
        "phase": "5b",
        "master_seed": MASTER_SEED,
        "configs": configs_out,
        "hash_collisions": hash_collisions,
        "end_to_end_misses": e2e_misses,
    }
    io_utils.write_json("results_v2/phase5b/sweep.json", doc, overwrite=True, seed=MASTER_SEED, mode="classical")
    print("PHASE_5B_SWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()

