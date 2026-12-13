"""Phase 4c Task 1: 50-image measurements for Variant A2 beside A and B from Phase 4a."""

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
from qsf2.crypto import sig_keygen
from qsf2.hybrid import A_SITES_PER_BLOCK, A_TOTAL_SITES
from qsf2.hybrid_a2 import A2_TOTAL_DATA_BITS, embed_A2, verify_A2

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

    p4a = json.loads((REPO_ROOT / "results_v2" / "phase4a" / "measure.json").read_text(encoding="utf-8"))
    summary_A = {k: v for k, v in p4a["variant_A"].items() if k != "per_image"}
    summary_B = {k: v for k, v in p4a["variant_B"].items() if k != "per_image"}

    _, sk = sig_keygen(seed=MASTER_SEED + 1)
    pk, _ = sig_keygen(seed=MASTER_SEED + 1)

    per_image_A2: list[dict[str, Any]] = []
    for i, e in enumerate(entries):
        img_path = REPO_ROOT / e["rel_path"]
        img = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
        file_sha = _sha256_bytes(img_path.read_bytes())
        px_sha = _sha256_bytes(img.tobytes())
        seed_i = MASTER_SEED + 100 + i

        t0 = time.perf_counter()
        res = embed_A2(img, sk, seed=seed_i)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        wm = res["watermarked"]

        t1 = time.perf_counter()
        ver = verify_A2(wm, pk)
        verify_ms = (time.perf_counter() - t1) * 1000.0
        assert ver["authentic_strict"] is True

        per_image_A2.append(
            {
                "index": i,
                "dataset": e["dataset"],
                "filename": e["filename"],
                "rel_path": e["rel_path"],
                "file_sha256": file_sha,
                "pixel_sha256": px_sha,
                "seed": seed_i,
                "psnr": float(peak_signal_noise_ratio(img, wm, data_range=255)),
                "ssim": float(structural_similarity(img, wm, data_range=255)),
                "pixels_changed": int(np.sum(wm != img)),
                "embed_ms": embed_ms,
                "verify_ms": verify_ms,
                "authentic_strict": ver["authentic_strict"],
            }
        )

    summary_A2 = {
        "bits_used": A2_TOTAL_DATA_BITS,
        "sites_total": A_TOTAL_SITES,
        "bits_per_block": A_SITES_PER_BLOCK,
        "fraction_pixels_carrying_data": float(A2_TOTAL_DATA_BITS / (256 * 256)),
        "fraction_pixels_sites": float(A_TOTAL_SITES / (256 * 256)),
        "psnr": _summarize([r["psnr"] for r in per_image_A2]),
        "ssim": _summarize([r["ssim"] for r in per_image_A2]),
        "pixels_changed": _summarize([float(r["pixels_changed"]) for r in per_image_A2]),
        "embed_ms": _summarize([r["embed_ms"] for r in per_image_A2]),
        "verify_ms": _summarize([r["verify_ms"] for r in per_image_A2]),
        "all_authentic_strict": all(r["authentic_strict"] for r in per_image_A2),
        "per_image": per_image_A2,
    }

    doc = {
        "phase": "4c",
        "master_seed": MASTER_SEED,
        "n_images": len(entries),
        "variant_A2": summary_A2,
        "phase4a_reference": {
            "variant_A": summary_A,
            "variant_B": summary_B,
        },
    }
    io_utils.write_json("results_v2/phase4c/measure_a2.json", doc, overwrite=True, seed=MASTER_SEED, mode="classical")

    print("PHASE_4C_MEASURE_A2_DONE")
    print(
        f"A2: bits={A2_TOTAL_DATA_BITS} PSNR={summary_A2['psnr']['mean']:.4f} "
        f"[{summary_A2['psnr']['min']:.4f},{summary_A2['psnr']['max']:.4f}] "
        f"SSIM={summary_A2['ssim']['mean']:.6f} embed_ms={summary_A2['embed_ms']['mean']:.2f} "
        f"verify_ms={summary_A2['verify_ms']['mean']:.2f}"
    )


if __name__ == "__main__":
    main()

