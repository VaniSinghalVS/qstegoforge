"""Phase 5a Part 4: Measurements across 50 images (MASTER_SEED=6200) for
ml-dsa-44, ml-dsa-65, ml-dsa-87, ed25519, W1, W2, W3, plus paired PSNR bootstrap diffs.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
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
from phase4b.run_benchmark import _bootstrap_mean_diff
from qsf2.baselines import (
    SIGNER_SPECS,
    embed_W1,
    embed_W2,
    embed_W3,
    embed_generic,
    signer_keygen,
    signer_n_sites,
    verify_W1,
    verify_W2,
    verify_W3,
    verify_generic,
)

MASTER_SEED = 6200
BOOTSTRAP_RESAMPLES = 10000


def _summarize(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    verify_locked.verify_locked()

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50
    imgs = [np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8) for e in entries]

    p4a = json.loads((REPO_ROOT / "results_v2" / "phase4a" / "measure.json").read_text(encoding="utf-8"))
    variant_B_ref = {k: v for k, v in p4a["variant_B"].items() if k != "per_image"}

    hmac_key = hashlib.sha3_256(b"QSF2-phase5a-measure-hmac-6200").digest()
    signers = ["ml-dsa-44", "ml-dsa-65", "ml-dsa-87", "ed25519"]
    all_schemes = signers + ["W1", "W2", "W3"]

    keys: dict[str, tuple[bytes, bytes]] = {
        s: signer_keygen(s, seed=MASTER_SEED + idx + 1) for idx, s in enumerate(signers)
    }

    per_scheme: dict[str, dict[str, Any]] = {}
    psnr_vectors: dict[str, np.ndarray] = {}

    for sch in all_schemes:
        psnrs: list[float] = []
        ssims: list[float] = []
        changed: list[float] = []
        embed_ms_list: list[float] = []
        verify_ms_list: list[float] = []
        bits_used = 0
        sites_per_block = 0

        for i, img in enumerate(imgs):
            seed_i = MASTER_SEED + 100 + i
            if sch in SIGNER_SPECS:
                pk, sk = keys[sch]
                t0 = time.perf_counter()
                er = embed_generic(img, sch, sk, seed=seed_i)
                embed_ms_list.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                vr = verify_generic(er["watermarked"], sch, pk)
                verify_ms_list.append((time.perf_counter() - t1) * 1000.0)
            elif sch == "W1":
                t0 = time.perf_counter()
                er = embed_W1(img, hmac_key, seed=seed_i)
                embed_ms_list.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                vr = verify_W1(er["watermarked"], hmac_key)
                verify_ms_list.append((time.perf_counter() - t1) * 1000.0)
            elif sch == "W2":
                t0 = time.perf_counter()
                er = embed_W2(img, hmac_key, seed=seed_i)
                embed_ms_list.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                vr = verify_W2(er["watermarked"], hmac_key)
                verify_ms_list.append((time.perf_counter() - t1) * 1000.0)
            else:
                t0 = time.perf_counter()
                er = embed_W3(img, hmac_key, seed=seed_i)
                embed_ms_list.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                vr = verify_W3(er["watermarked"], hmac_key)
                verify_ms_list.append((time.perf_counter() - t1) * 1000.0)

            assert vr["authentic_strict"] is True
            wm = er["watermarked"]
            bits_used = er["info"]["bits_used"]
            sites_per_block = er["info"]["sites_per_block"]
            psnrs.append(float(peak_signal_noise_ratio(img, wm, data_range=255)))
            ssims.append(float(structural_similarity(img, wm, data_range=255)))
            changed.append(float(np.sum(wm != img)))

        psnr_vectors[sch] = np.asarray(psnrs, dtype=np.float64)
        meta_entry: dict[str, Any] = {
            "sites_per_block": sites_per_block,
            "total_bits": bits_used,
            "fraction_pixels_carrying_data": float(bits_used / (256 * 256)),
            "psnr": _summarize(psnrs),
            "ssim": _summarize(ssims),
            "pixels_changed": _summarize(changed),
            "embed_ms": _summarize(embed_ms_list),
            "verify_ms": _summarize(verify_ms_list),
        }
        if sch in SIGNER_SPECS:
            spec = SIGNER_SPECS[sch]
            meta_entry["sig_bytes"] = spec["sig_bytes"]
            meta_entry["pk_bytes"] = spec["pk_bytes"]
            meta_entry["nist_category"] = spec["nist_category"]
            meta_entry["quantum_status"] = spec["quantum_status"]
        else:
            meta_entry["sig_bytes"] = 0
            meta_entry["pk_bytes"] = 0
            meta_entry["nist_category"] = None
            meta_entry["quantum_status"] = "classical symmetric HMAC-SHA256 (shared secret)"

        per_scheme[sch] = meta_entry

    paired_diffs = {
        "ml_dsa_44_minus_ed25519": _bootstrap_mean_diff(
            psnr_vectors["ml-dsa-44"] - psnr_vectors["ed25519"], MASTER_SEED + 1000, BOOTSTRAP_RESAMPLES
        ),
        "ed25519_minus_W3": _bootstrap_mean_diff(
            psnr_vectors["ed25519"] - psnr_vectors["W3"], MASTER_SEED + 1001, BOOTSTRAP_RESAMPLES
        ),
        "ml_dsa_65_minus_ml_dsa_44": _bootstrap_mean_diff(
            psnr_vectors["ml-dsa-65"] - psnr_vectors["ml-dsa-44"], MASTER_SEED + 1002, BOOTSTRAP_RESAMPLES
        ),
        "ml_dsa_87_minus_ml_dsa_44": _bootstrap_mean_diff(
            psnr_vectors["ml-dsa-87"] - psnr_vectors["ml-dsa-44"], MASTER_SEED + 1003, BOOTSTRAP_RESAMPLES
        ),
    }

    doc = {
        "phase": "5a",
        "master_seed": MASTER_SEED,
        "n_images": len(imgs),
        "schemes": per_scheme,
        "paired_psnr_differences_db": paired_diffs,
        "phase4a_variant_B_reference": variant_B_ref,
    }
    io_utils.write_json("results_v2/phase5a/measure.json", doc, overwrite=True, seed=MASTER_SEED, mode="classical")

    print("PHASE_5A_MEASURE_DONE")
    for sch in all_schemes:
        d = per_scheme[sch]
        print(
            f"{sch:10s} | sites={d['sites_per_block']:3d} bits={d['total_bits']:5d} frac={d['fraction_pixels_carrying_data']:.4f} "
            f"PSNR={d['psnr']['mean']:.4f} SSIM={d['ssim']['mean']:.6f} embed_ms={d['embed_ms']['mean']:.2f} "
            f"verify_ms={d['verify_ms']['mean']:.2f} pk={d['pk_bytes']} sig={d['sig_bytes']}"
        )
    print(f"variant_B  | PSNR={variant_B_ref['psnr']['mean']:.4f} SSIM={variant_B_ref['ssim']['mean']:.6f}")
    for dk, dv in paired_diffs.items():
        print(f"{dk:28s}: mean={dv['mean_diff_A_minus_B']:+.4f} dB 95%CI=[{dv['ci_low_95']:+.4f}, {dv['ci_high_95']:+.4f}]")


if __name__ == "__main__":
    main()

