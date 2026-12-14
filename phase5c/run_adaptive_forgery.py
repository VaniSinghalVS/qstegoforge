"""Phase 5c Part 3: Adaptive digest-collision forgery against A2 (verify_sweep) and A3 (verify_A3)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from qsf2.a3 import embed_A3, verify_A3
from qsf2.crypto import IMG, sig_keygen
from qsf2.sweep import _cached_sites_and_mask, block_digests_masked_s, embed_sweep, sweep_config, verify_sweep

SEED_BASE = 9500
HARD_CAP_TRIALS = 30_000_000
CONFIGS: list[tuple[int, int, int]] = [
    (16, 8, 10),
    (16, 16, 10),
    (8, 8, 10),
    (8, 16, 10),
    (16, 24, 3),
]


def _run_one_forgery(
    wm_sw: np.ndarray,
    wm_a3: np.ndarray,
    s: int,
    d: int,
    b: int,
    pk: bytes,
) -> dict[str, Any]:
    cfg = sweep_config(s, d)
    bps = cfg["blocks_per_side"]
    d_bytes = cfg["d_bytes"]
    sites, site_mask = _cached_sites_and_mask(s, d)
    site_set_b = set(sites[b])
    non_sites_b = [off for off in range(s * s) if off not in site_set_b]

    # Pick up to 25 non-site pixels for the visible edit, leaving at least max(d + 4, 20)
    # non-site pixels for the counter (for s=8, d=16 only 29 non-sites exist -> 9 edit pixels).
    min_counter_bits = min(len(non_sites_b) - 1, max(d + 4, 20))
    n_edit = min(25, len(non_sites_b) - min_counter_bits)
    edit_offs = non_sites_b[:n_edit]
    ctr_offs = non_sites_b[n_edit:]
    assert len(ctr_offs) >= 1 and (1 << len(ctr_offs)) > (1 << d) or len(ctr_offs) >= 20

    by, bx = divmod(b, bps)
    y0, y1, x0, x1 = by * s, (by + 1) * s, bx * s, (bx + 1) * s

    # Target digest stored in block b's own d-bit table (identical for wm_sw and wm_a3)
    target_digest = block_digests_masked_s(wm_sw, site_mask, s, d_bytes)[b]

    cand = wm_sw.copy()
    blk = cand[y0:y1, x0:x1].copy()
    old_vals = [int(blk[divmod(off, s)]) for off in edit_offs]
    const_val = 210 if (sum(old_vals) / len(old_vals)) < 128 else 30
    for off in edit_offs:
        r, c = divmod(off, s)
        ov = int(blk[r, c])
        nv = const_val
        if abs(nv - ov) < 40:
            nv = (ov + 64) & 0xFF
        blk[r, c] = np.uint8(nv)

    # Search counter over LSBs of ctr_offs in the M-masked block (sites[b] have bit 0 cleared)
    blk_m = blk.copy()
    for off in sites[b]:
        r, c = divmod(int(off), s)
        blk_m[r, c] &= np.uint8(0xFE)
    blk_flat = bytearray(np.ascontiguousarray(blk_m, dtype=np.uint8).tobytes())
    prefix = b"QSF2-block" + b.to_bytes(2, "big")
    sha3_256 = hashlib.sha3_256

    n_ctr = len(ctr_offs)
    max_trials = min(HARD_CAP_TRIALS, 1 << min(n_ctr, 30))

    found = False
    trials = 0
    t0 = time.perf_counter()
    for ctr in range(max_trials):
        trials = ctr + 1
        for k in range(n_ctr):
            off = ctr_offs[k]
            blk_flat[off] = (blk_flat[off] & 0xFE) | ((ctr >> k) & 1)
        if sha3_256(prefix + blk_flat).digest()[:d_bytes] == target_digest:
            found = True
            break
    elapsed = time.perf_counter() - t0

    # Apply the non-site edits + counter LSBs onto wm_sw and wm_a3 (preserving all site pixels!)
    forged_m = np.frombuffer(bytes(blk_flat), dtype=np.uint8).reshape((s, s))
    forged_sw = wm_sw.copy()
    forged_a3 = wm_a3.copy()
    for off in edit_offs + ctr_offs:
        r, c = divmod(off, s)
        forged_sw[y0 + r, x0 + c] = forged_m[r, c]
        forged_a3[y0 + r, x0 + c] = forged_m[r, c]

    # Verify forged images differ from originals ONLY inside block b
    outside_mask = np.ones((IMG, IMG), dtype=bool)
    outside_mask[y0:y1, x0:x1] = False
    assert np.array_equal(forged_sw[outside_mask], wm_sw[outside_mask])
    assert np.array_equal(forged_a3[outside_mask], wm_a3[outside_mask])

    v_sw = verify_sweep(forged_sw, s, d, pk)
    v_a3 = verify_A3(forged_a3, s, d, pk)

    return {
        "block": b,
        "n_edit_pixels": n_edit,
        "n_counter_pixels": n_ctr,
        "found": found,
        "trials": trials,
        "seconds": elapsed,
        "verify_sweep_authentic_strict": bool(v_sw["authentic_strict"]),
        "verify_A3_authentic_strict": bool(v_a3["authentic_strict"]),
        "verify_A3_sig_valid": bool(v_a3["sig_valid"]),
        "verify_A3_n_flagged": int(v_a3["n_flagged"]),
    }


def main() -> None:
    verify_locked.verify_locked()

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    imgs = [np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8) for e in manifest["entries"]]

    pk, sk = sig_keygen(seed=SEED_BASE + 1)

    results: dict[str, Any] = {}
    total_trials_all = 0
    total_sec_all = 0.0

    for s, d, n_forgeries in CONFIGS:
        cfg = sweep_config(s, d)
        n_blocks = cfg["n_blocks"]
        rng = np.random.default_rng(SEED_BASE + s * 100 + d)
        runs: list[dict[str, Any]] = []

        for f_idx in range(n_forgeries):
            img_idx = int(rng.integers(0, len(imgs)))
            b = int(rng.integers(0, n_blocks))
            seed_emb = SEED_BASE + 1000 + s * 100 + d * 10 + f_idx
            wm_sw = embed_sweep(imgs[img_idx], s, d, sk, seed=seed_emb)["watermarked"]
            wm_a3 = embed_A3(imgs[img_idx], s, d, sk, seed=seed_emb)["watermarked"]
            r = _run_one_forgery(wm_sw, wm_a3, s, d, b, pk)
            r["image_index"] = img_idx
            r["embed_seed"] = seed_emb
            runs.append(r)
            total_trials_all += r["trials"]
            total_sec_all += r["seconds"]

        trials_list = [r["trials"] for r in runs]
        sec_list = [r["seconds"] for r in runs]
        key = f"s{s}_d{d}"
        results[key] = {
            "s": s,
            "d": d,
            "n_forgeries": n_forgeries,
            "found_count": sum(1 for r in runs if r["found"]),
            "trials_mean": float(np.mean(trials_list)),
            "trials_min": int(np.min(trials_list)),
            "trials_max": int(np.max(trials_list)),
            "seconds_mean": float(np.mean(sec_list)),
            "seconds_total": float(np.sum(sec_list)),
            "verify_sweep_accepted": sum(1 for r in runs if r["verify_sweep_authentic_strict"]),
            "verify_A3_accepted": sum(1 for r in runs if r["verify_A3_authentic_strict"]),
            "runs": runs,
        }
        print(
            f"[ADAPTIVE {key}] found={results[key]['found_count']}/{n_forgeries} "
            f"trials_mean={results[key]['trials_mean']:.1f} [{results[key]['trials_min']},{results[key]['trials_max']}] "
            f"sec_mean={results[key]['seconds_mean']:.4f}s sw_acc={results[key]['verify_sweep_accepted']}/{n_forgeries} "
            f"a3_acc={results[key]['verify_A3_accepted']}/{n_forgeries}",
            flush=True,
        )

    hash_rate = float(total_trials_all / total_sec_all) if total_sec_all > 0 else 0.0
    extrapolation = {
        "label": "EXTRAPOLATION from measured hash rate on this CPU",
        "measured_hash_rate_trials_per_sec": hash_rate,
        "d32_expected_trials": float(2**32),
        "d32_expected_seconds": float((2**32) / hash_rate) if hash_rate > 0 else None,
        "d32_expected_hours": float((2**32) / hash_rate / 3600.0) if hash_rate > 0 else None,
        "d48_expected_trials": float(2**48),
        "d48_expected_seconds": float((2**48) / hash_rate) if hash_rate > 0 else None,
        "d48_expected_years": float((2**48) / hash_rate / (3600.0 * 24.0 * 365.25)) if hash_rate > 0 else None,
    }

    doc = {
        "phase": "5c",
        "seed_base": SEED_BASE,
        "hard_cap_trials": HARD_CAP_TRIALS,
        "results": results,
        "extrapolation": extrapolation,
    }
    io_utils.write_json("results_v2/phase5c/adaptive_forgery.json", doc, overwrite=True, seed=SEED_BASE, mode="classical")
    print(
        f"HASH_RATE={hash_rate:.1f} trials/s | EXTRAP d=32: {extrapolation['d32_expected_hours']:.2f}h | d=48: {extrapolation['d48_expected_years']:.2f}y",
        flush=True,
    )


if __name__ == "__main__":
    main()
