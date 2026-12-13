"""Phase 4a measurements across all 50 benchmark images for Variant A and Variant B."""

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
from qsf2.crypto import kem_keygen, sig_keygen
from qsf2.hybrid import (
    A_SITES_PER_BLOCK,
    A_STREAM_BITS,
    A_TOTAL_SITES,
    B_PAYLOAD_SITES_PER_BLOCK,
    B_STREAM_BITS,
    B_TOTAL_CRED_SITES,
    B_TOTAL_SITES_PER_BLOCK,
    embed_A,
    embed_B,
    verify_A,
    verify_B,
)

MASTER_SEED = 6100


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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

    cap_report = json.loads((REPO_ROOT / "results_v2" / "phase2b" / "capacity_report.json").read_text(encoding="utf-8"))
    n256_v3 = next(
        r for r in cap_report["task2_budget_model"]["rows"] if r["N"] == 256 and r["variant"] == "V3"
    )
    phase2b_pred_v3 = {
        "N": n256_v3["N"],
        "variant": n256_v3["variant"],
        "total_bits": n256_v3["total_bits"],
        "fraction": n256_v3["fraction"],
        "predicted_changed_pixels": n256_v3["predicted_changed_pixels"],
        "predicted_mse": n256_v3["predicted_mse"],
        "predicted_psnr": n256_v3["predicted_psnr"],
    }

    ek, dk = kem_keygen(seed=MASTER_SEED)
    pk, sk = sig_keygen(seed=MASTER_SEED + 1)

    per_image_A: list[dict[str, Any]] = []
    per_image_B: list[dict[str, Any]] = []

    for i, e in enumerate(entries):
        img_path = REPO_ROOT / e["rel_path"]
        img = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
        file_sha = _sha256_bytes(img_path.read_bytes())
        px_sha = _sha256_bytes(img.tobytes())
        seed_i = MASTER_SEED + 100 + i

        # Variant A
        t0 = time.perf_counter()
        res_a = embed_A(img, sk, seed=seed_i)
        embed_ms_a = (time.perf_counter() - t0) * 1000.0
        wm_a = res_a["watermarked"]

        t1 = time.perf_counter()
        ver_a = verify_A(wm_a, pk)
        verify_ms_a = (time.perf_counter() - t1) * 1000.0
        assert ver_a["authentic_strict"] is True

        psnr_a = float(peak_signal_noise_ratio(img, wm_a, data_range=255))
        ssim_a = float(structural_similarity(img, wm_a, data_range=255))
        changed_a = int(np.sum(wm_a != img))

        per_image_A.append(
            {
                "index": i,
                "dataset": e["dataset"],
                "filename": e["filename"],
                "rel_path": e["rel_path"],
                "file_sha256": file_sha,
                "pixel_sha256": px_sha,
                "seed": seed_i,
                "psnr": psnr_a,
                "ssim": ssim_a,
                "pixels_changed": changed_a,
                "embed_ms": embed_ms_a,
                "verify_ms": verify_ms_a,
                "authentic_strict": ver_a["authentic_strict"],
            }
        )

        # Variant B
        t0 = time.perf_counter()
        res_b = embed_B(img, ek, sk, seed=seed_i)
        embed_ms_b = (time.perf_counter() - t0) * 1000.0
        wm_b = res_b["watermarked"]

        t1 = time.perf_counter()
        ver_b = verify_B(wm_b, dk, pk)
        verify_ms_b = (time.perf_counter() - t1) * 1000.0
        assert ver_b["authentic_strict"] is True

        psnr_b = float(peak_signal_noise_ratio(img, wm_b, data_range=255))
        ssim_b = float(structural_similarity(img, wm_b, data_range=255))
        changed_b = int(np.sum(wm_b != img))

        per_image_B.append(
            {
                "index": i,
                "dataset": e["dataset"],
                "filename": e["filename"],
                "rel_path": e["rel_path"],
                "file_sha256": file_sha,
                "pixel_sha256": px_sha,
                "seed": seed_i,
                "psnr": psnr_b,
                "ssim": ssim_b,
                "pixels_changed": changed_b,
                "embed_ms": embed_ms_b,
                "verify_ms": verify_ms_b,
                "authentic_strict": ver_b["authentic_strict"],
            }
        )

    b_bits_used = B_STREAM_BITS + 256 * B_PAYLOAD_SITES_PER_BLOCK
    b_sites_total = B_TOTAL_CRED_SITES + 256 * B_PAYLOAD_SITES_PER_BLOCK

    psnr_sum_a = _summarize([r["psnr"] for r in per_image_A])
    psnr_sum_b = _summarize([r["psnr"] for r in per_image_B])

    summary_A = {
        "bits_used": A_STREAM_BITS,
        "sites_total": A_TOTAL_SITES,
        "bits_per_block": A_SITES_PER_BLOCK,
        "fraction_pixels_carrying_data": float(A_STREAM_BITS / (256 * 256)),
        "fraction_pixels_sites": float(A_TOTAL_SITES / (256 * 256)),
        "psnr": psnr_sum_a,
        "ssim": _summarize([r["ssim"] for r in per_image_A]),
        "pixels_changed": _summarize([float(r["pixels_changed"]) for r in per_image_A]),
        "embed_ms": _summarize([r["embed_ms"] for r in per_image_A]),
        "verify_ms": _summarize([r["verify_ms"] for r in per_image_A]),
        "all_authentic_strict": all(r["authentic_strict"] for r in per_image_A),
        "per_image": per_image_A,
    }

    summary_B = {
        "bits_used": b_bits_used,
        "sites_total": b_sites_total,
        "bits_per_block": B_TOTAL_SITES_PER_BLOCK,
        "fraction_pixels_carrying_data": float(b_bits_used / (256 * 256)),
        "fraction_pixels_sites": float(b_sites_total / (256 * 256)),
        "psnr": psnr_sum_b,
        "ssim": _summarize([r["ssim"] for r in per_image_B]),
        "pixels_changed": _summarize([float(r["pixels_changed"]) for r in per_image_B]),
        "embed_ms": _summarize([r["embed_ms"] for r in per_image_B]),
        "verify_ms": _summarize([r["verify_ms"] for r in per_image_B]),
        "all_authentic_strict": all(r["authentic_strict"] for r in per_image_B),
        "per_image": per_image_B,
    }

    doc = {
        "phase": "4a",
        "master_seed": MASTER_SEED,
        "n_images": len(entries),
        "variant_A": summary_A,
        "variant_B": summary_B,
        "phase2b_capacity_model_v3": phase2b_pred_v3,
        "comparison_against_phase2b_v3": {
            "variant_A_psnr_minus_v3_pred": float(psnr_sum_a["mean"] - phase2b_pred_v3["predicted_psnr"]),
            "variant_B_psnr_minus_v3_pred": float(psnr_sum_b["mean"] - phase2b_pred_v3["predicted_psnr"]),
        },
    }

    io_utils.write_json(
        "results_v2/phase4a/measure.json",
        doc,
        overwrite=True,
        seed=MASTER_SEED,
        mode="classical",
    )

    print("PHASE_4A_MEASURE_DONE")
    print(f"A: bits={A_STREAM_BITS} ({A_SITES_PER_BLOCK}/blk, frac={summary_A['fraction_pixels_carrying_data']:.4f}) PSNR={psnr_sum_a['mean']:.4f} [{psnr_sum_a['min']:.4f},{psnr_sum_a['max']:.4f}] SSIM={summary_A['ssim']['mean']:.6f} embed_ms={summary_A['embed_ms']['mean']:.2f} verify_ms={summary_A['verify_ms']['mean']:.2f}")
    print(f"B: bits={b_bits_used} ({B_TOTAL_SITES_PER_BLOCK}/blk, frac={summary_B['fraction_pixels_carrying_data']:.4f}) PSNR={psnr_sum_b['mean']:.4f} [{psnr_sum_b['min']:.4f},{psnr_sum_b['max']:.4f}] SSIM={summary_B['ssim']['mean']:.6f} embed_ms={summary_B['embed_ms']['mean']:.2f} verify_ms={summary_B['verify_ms']['mean']:.2f}")
    print(f"Phase2B V3 pred PSNR={phase2b_pred_v3['predicted_psnr']:.4f} | A_diff={doc['comparison_against_phase2b_v3']['variant_A_psnr_minus_v3_pred']:+.4f} | B_diff={doc['comparison_against_phase2b_v3']['variant_B_psnr_minus_v3_pred']:+.4f}")


if __name__ == "__main__":
    main()

