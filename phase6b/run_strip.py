"""Phase 6b: Metadata stripping, lossless/destructive round trips, and file size measurements."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from phase4b.run_benchmark import _bootstrap_mean_diff
from phase6b.ops import (
    build_standin_png_bytes,
    check_standin_chunk_and_verify,
    magick_available,
    pixel_exact,
    run_operation,
)
from qsf2.a3 import embed_A3, verify_A3
from qsf2.crypto import N_BLOCKS, sig_keygen
from qsf2.metrics import wilson_ci

MASTER_SEED = 9600
BOOTSTRAP_RESAMPLES = 10000

OPERATIONS = [
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
    "L6",
    "L7_none",
    "L7_lzw",
    "L8",
    "L9",
    "L10",
    "L11",
    "L12",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
]


def _pil_png_size(arr: np.ndarray, **kwargs: Any) -> int:
    b = io.BytesIO()
    Image.fromarray(arr, mode="L").save(b, format="PNG", **kwargs)
    return len(b.getvalue())


def _pil_png_bytes(arr: np.ndarray, **kwargs: Any) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr, mode="L").save(b, format="PNG", **kwargs)
    return b.getvalue()


def main() -> None:
    verify_locked.verify_locked()

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50

    imgs = [np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8) for e in entries]
    pk, sk = sig_keygen(seed=MASTER_SEED + 1)

    wms: list[np.ndarray] = []
    wm_png_bytes: list[bytes] = []
    standin_png_bytes: list[bytes] = []

    orig_default_sizes: list[int] = []
    orig_c9_sizes: list[int] = []
    a3_default_sizes: list[int] = []
    a3_c9_sizes: list[int] = []
    standin_sizes: list[int] = []

    for i, img in enumerate(imgs):
        seed_i = MASTER_SEED + 10 + i
        wm = embed_A3(img, 16, 32, sk, seed=seed_i)["watermarked"]
        wms.append(wm)

        wm_b_def = _pil_png_bytes(wm)
        wm_png_bytes.append(wm_b_def)

        si_b = build_standin_png_bytes(img, pk, sk, seed=seed_i)
        standin_png_bytes.append(si_b)

        orig_default_sizes.append(_pil_png_size(img))
        orig_c9_sizes.append(_pil_png_size(img, compress_level=9))
        a3_default_sizes.append(len(wm_b_def))
        a3_c9_sizes.append(_pil_png_size(wm, compress_level=9))
        standin_sizes.append(len(si_b))

    op_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_dir = Path(tmp_s)
        for op_id in OPERATIONS:
            if op_id == "L12" and not magick_available():
                op_results[op_id] = {
                    "available": False,
                    "library": "ImageMagick",
                    "note": "magick not found on PATH",
                }
                print(f"[{op_id:7s}] NOT AVAILABLE (magick not on PATH)", flush=True)
                continue

            px_exact_wm = 0
            a3_strict_ok = 0
            flagged_fracs: list[float] = []
            chunk_survived_cnt = 0
            meta_sig_valid_cnt = 0
            lib_used = ""
            note = ""
            wrote_temp_png = False

            for i in range(50):
                op_seed = MASTER_SEED + 1000 + i
                res_wm = run_operation(op_id, wm_png_bytes[i], seed=op_seed, tmp_dir=tmp_dir)
                res_si = run_operation(op_id, standin_png_bytes[i], seed=op_seed, tmp_dir=tmp_dir)
                lib_used = res_wm["library"]
                note = res_wm["note"]
                wrote_temp_png = bool(res_wm["wrote_temp_png"])

                out_wm = res_wm["array"]
                if pixel_exact(wms[i], out_wm):
                    px_exact_wm += 1
                vr = verify_A3(out_wm, 16, 32, pk)
                if vr["authentic_strict"]:
                    a3_strict_ok += 1
                flagged_fracs.append(float(vr["n_flagged"] / N_BLOCKS))

                c_surv, s_ok = check_standin_chunk_and_verify(res_si["out_bytes"], res_si["array"])
                if c_surv:
                    chunk_survived_cnt += 1
                if s_ok:
                    meta_sig_valid_cnt += 1

            op_results[op_id] = {
                "available": True,
                "library": lib_used,
                "note": note,
                "wrote_temp_png": wrote_temp_png,
                "n_images": 50,
                "pixel_exact_count": px_exact_wm,
                "a3_authentic_strict": wilson_ci(a3_strict_ok, 50),
                "mean_flagged_fraction": float(np.mean(flagged_fracs)),
                "metadata_standin_chunk_survived_count": chunk_survived_cnt,
                "metadata_standin_sig_valid_count": meta_sig_valid_cnt,
            }
            ci = op_results[op_id]["a3_authentic_strict"]
            print(
                f"[{op_id:7s}] px_exact={px_exact_wm:2d}/50 | A3_ok={a3_strict_ok:2d}/50 "
                f"[{ci['ci_low']:.3f},{ci['ci_high']:.3f}] | flag_frac={np.mean(flagged_fracs):.4f} | "
                f"meta_chunk={chunk_survived_cnt:2d}/50 meta_sig={meta_sig_valid_cnt:2d}/50",
                flush=True,
            )

    orig_d = np.asarray(orig_default_sizes, dtype=np.float64)
    orig_c9 = np.asarray(orig_c9_sizes, dtype=np.float64)
    a3_d = np.asarray(a3_default_sizes, dtype=np.float64)
    a3_c9 = np.asarray(a3_c9_sizes, dtype=np.float64)
    si_d = np.asarray(standin_sizes, dtype=np.float64)

    file_sizes = {
        "n_images": 50,
        "original_default_png_mean_bytes": float(np.mean(orig_d)),
        "original_compress9_png_mean_bytes": float(np.mean(orig_c9)),
        "a3_default_png_mean_bytes": float(np.mean(a3_d)),
        "a3_compress9_png_mean_bytes": float(np.mean(a3_c9)),
        "metadata_standin_png_mean_bytes": float(np.mean(si_d)),
        "in_band_cost_default_bytes": _bootstrap_mean_diff(a3_d - orig_d, MASTER_SEED + 10, BOOTSTRAP_RESAMPLES),
        "in_band_cost_compress9_bytes": _bootstrap_mean_diff(a3_c9 - orig_c9, MASTER_SEED + 11, BOOTSTRAP_RESAMPLES),
        "metadata_standin_cost_bytes": _bootstrap_mean_diff(si_d - orig_d, MASTER_SEED + 12, BOOTSTRAP_RESAMPLES),
        "in_band_minus_metadata_default_bytes": _bootstrap_mean_diff(a3_d - si_d, MASTER_SEED + 13, BOOTSTRAP_RESAMPLES),
    }

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules

    doc = {
        "phase": "6b",
        "master_seed": MASTER_SEED,
        "standin_label": "metadata_standin_NOT_C2PA",
        "operations": op_results,
        "file_sizes_bytes": file_sizes,
    }
    io_utils.write_json("results_v2/phase6b/strip_report.json", doc, overwrite=True, seed=MASTER_SEED, mode="classical")
    print("PHASE_6B_DONE", flush=True)


if __name__ == "__main__":
    main()

