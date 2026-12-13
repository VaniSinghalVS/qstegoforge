"""Phase 4c Task 4: Resize-only control vs real SD diffusion outside-mask pixel changes."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from phase4b.run_diffusion import MANIFEST_DEFAULT, verify_and_load_manifest

IMG_SIZE = 256
SD_SIZE = 512


def resize_roundtrip_pil(orig_gray_u8: np.ndarray) -> np.ndarray:
    """Reproduce phase3b/generate_edits.py exact PIL resize round-trip without diffusion:
    grayscale -> RGB -> resize(512, BICUBIC) -> resize(256, BOX) -> convert('L').
    """
    src_img = Image.fromarray(orig_gray_u8, mode="L")
    rgb_512 = src_img.convert("RGB").resize((SD_SIZE, SD_SIZE), resample=Image.Resampling.BICUBIC)
    out_256_l = rgb_512.resize((IMG_SIZE, IMG_SIZE), resample=Image.Resampling.BOX).convert("L")
    return np.asarray(out_256_l, dtype=np.uint8)


def _outside_stats(cand: np.ndarray, orig: np.ndarray, mask_arr: np.ndarray) -> dict[str, float | int]:
    outside = mask_arr == 0
    diff = np.abs(cand.astype(np.int32) - orig.astype(np.int32))[outside]
    n_out = int(diff.size)
    return {
        "outside_pixels": n_out,
        "fraction_changed": float(np.sum(diff > 0) / n_out),
        "fraction_gt_2": float(np.sum(diff > 2) / n_out),
        "fraction_gt_8": float(np.sum(diff > 8) / n_out),
        "mean_abs_diff": float(np.mean(diff)),
        "p50_abs_diff": float(np.percentile(diff, 50)),
        "p95_abs_diff": float(np.percentile(diff, 95)),
    }


def _agg_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["fraction_changed", "fraction_gt_2", "fraction_gt_8", "mean_abs_diff", "p50_abs_diff", "p95_abs_diff"]
    return {
        "n_edits": len(rows),
        **{f"{k}_mean": float(np.mean([r[k] for r in rows])) for k in keys},
        "fraction_changed_min": float(np.min([r["fraction_changed"] for r in rows])),
        "fraction_changed_max": float(np.max([r["fraction_changed"] for r in rows])),
        "mean_abs_diff_min": float(np.min([r["mean_abs_diff"] for r in rows])),
        "mean_abs_diff_max": float(np.max([r["mean_abs_diff"] for r in rows])),
    }


def main() -> None:
    verify_locked.verify_locked()
    edits = verify_and_load_manifest(MANIFEST_DEFAULT, REPO_ROOT)

    resize_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []

    for e in edits:
        orig = e["orig_arr"]
        mask_arr = e["mask_arr"]
        raw_arr = e["raw_arr"]
        rt_arr = resize_roundtrip_pil(orig)

        st_rt = _outside_stats(rt_arr, orig, mask_arr)
        st_raw = _outside_stats(raw_arr, orig, mask_arr)

        resize_rows.append({"tag": e["tag"], "size": int(e["size"]), **st_rt})
        raw_rows.append({"tag": e["tag"], "size": int(e["size"]), **st_raw})

    doc = {
        "phase": "4c",
        "n_edits": len(edits),
        "resize_roundtrip": {
            "overall": _agg_stats(resize_rows),
            "by_size": {
                "64": _agg_stats([r for r in resize_rows if r["size"] == 64]),
                "128": _agg_stats([r for r in resize_rows if r["size"] == 128]),
            },
            "per_edit": resize_rows,
        },
        "real_diffusion_raw": {
            "overall": _agg_stats(raw_rows),
            "by_size": {
                "64": _agg_stats([r for r in raw_rows if r["size"] == 64]),
                "128": _agg_stats([r for r in raw_rows if r["size"] == 128]),
            },
            "per_edit": raw_rows,
        },
    }
    io_utils.write_json("results_v2/phase4c/resize_control.json", doc, overwrite=True, seed=5100, mode="classical")

    print("PHASE_4C_RESIZE_CONTROL_DONE")
    rt_ov = doc["resize_roundtrip"]["overall"]
    rw_ov = doc["real_diffusion_raw"]["overall"]
    print(
        f"RESIZE_ONLY overall: frac_chg={rt_ov['fraction_changed_mean']:.4f} "
        f"frac_gt2={rt_ov['fraction_gt_2_mean']:.4f} frac_gt8={rt_ov['fraction_gt_8_mean']:.4f} "
        f"mean_abs={rt_ov['mean_abs_diff_mean']:.4f} p50={rt_ov['p50_abs_diff_mean']:.2f} p95={rt_ov['p95_abs_diff_mean']:.2f}"
    )
    print(
        f"REAL_RAW    overall: frac_chg={rw_ov['fraction_changed_mean']:.4f} "
        f"frac_gt2={rw_ov['fraction_gt_2_mean']:.4f} frac_gt8={rw_ov['fraction_gt_8_mean']:.4f} "
        f"mean_abs={rw_ov['mean_abs_diff_mean']:.4f} p50={rw_ov['p50_abs_diff_mean']:.2f} p95={rw_ov['p95_abs_diff_mean']:.2f}"
    )


if __name__ == "__main__":
    main()

