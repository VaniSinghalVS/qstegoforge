"""Phase 5c Part 4: A3 benchmark spot check for (16,32), (8,8), (8,16) vs Phase 5b."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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
from phase5b.run_sweep import N_ATTACK_REPEATS, N_CLEAN_SEEDS, _pixel_resolution_bound
from qsf2.a3 import embed_A3, verify_A3
from qsf2.crypto import sig_keygen
from qsf2.metrics import confusion_and_scores, pixel_changed_any, wilson_ci

MASTER_SEED = 6300
SPOT_CONFIGS = [(16, 32), (8, 8), (8, 16)]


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

    p5b = json.loads((REPO_ROOT / "results_v2" / "phase5b" / "sweep.json").read_text(encoding="utf-8"))
    pk, sk = sig_keygen(seed=MASTER_SEED + 1)

    configs_out: dict[str, Any] = {}
    for s, d in SPOT_CONFIGS:
        key = f"s{s}_d{d}"
        t_cfg = time.perf_counter()

        clean_fp = 0
        primary_wms: list[np.ndarray] = []
        for i, img in enumerate(imgs):
            for k in range(N_CLEAN_SEEDS):
                wm = embed_A3(img, s, d, sk, seed=MASTER_SEED + k * 100 + i)["watermarked"]
                vr = verify_A3(wm, s, d, pk)
                if not vr["authentic_strict"]:
                    clean_fp += 1
                if k == 0:
                    primary_wms.append(wm)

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
                    vr = verify_A3(atk_img, s, d, pk)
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

        # 120 composited diffusion evaluations
        d_det = 0
        d_n = 0
        d_f1: list[float] = []
        d_iou: list[float] = []
        d_bound: list[float] = []
        for _, img_edits in by_image_diff.items():
            orig = img_edits[0]["orig_arr"]
            for seed in EMBED_SEEDS:
                wm = embed_A3(orig, s, d, sk, seed=seed)["watermarked"]
                for e in img_edits:
                    comp = composite(wm, e["raw_arr"], e["mask_arr"])
                    vr = verify_A3(comp, s, d, pk)
                    gt_px = pixel_changed_any(wm, comp)
                    d_n += 1
                    if not vr["authentic_strict"]:
                        d_det += 1
                    sc = confusion_and_scores(vr["flagged_pixel_mask"], gt_px)
                    d_f1.append(sc["f1"])
                    d_iou.append(sc["iou"])
                    d_bound.append(_pixel_resolution_bound(gt_px, s))

        a3_loc = {
            "clean_fp": wilson_ci(clean_fp, 50 * N_CLEAN_SEEDS),
            "n_nonempty_gt_pixel": nonempty_n,
            "detection_rate": wilson_ci(det_k, nonempty_n),
            "false_accept_rate": wilson_ci(fa_k, nonempty_n),
            "mean_pixel_precision": float(np.mean(px_p)),
            "mean_pixel_recall": float(np.mean(px_r)),
            "mean_pixel_f1": float(np.mean(px_f1)),
            "mean_pixel_iou": float(np.mean(px_iou)),
            "mean_resolution_bound_iou": float(np.mean(px_bound)),
        }
        a3_diff = {
            "n_evals": d_n,
            "detection_rate": wilson_ci(d_det, d_n),
            "mean_pixel_f1": float(np.mean(d_f1)),
            "mean_pixel_iou": float(np.mean(d_iou)),
            "mean_resolution_bound_iou": float(np.mean(d_bound)),
        }
        p5b_loc = p5b["configs"][key]["localization"]
        p5b_diff = p5b["configs"][key]["diffusion_composited"]

        configs_out[key] = {
            "a3_localization": a3_loc,
            "a3_diffusion_composited": a3_diff,
            "phase5b_localization": p5b_loc,
            "phase5b_diffusion_composited": p5b_diff,
            "paired_diff_a3_minus_5b": {
                "loc_det_rate_diff": float(a3_loc["detection_rate"]["rate"] - p5b_loc["detection_rate"]["rate"]),
                "loc_pixel_f1_diff": float(a3_loc["mean_pixel_f1"] - p5b_loc["mean_pixel_f1"]),
                "loc_pixel_iou_diff": float(a3_loc["mean_pixel_iou"] - p5b_loc["mean_pixel_iou"]),
                "diff_pixel_f1_diff": float(a3_diff["mean_pixel_f1"] - p5b_diff["mean_pixel_f1"]),
                "diff_pixel_iou_diff": float(a3_diff["mean_pixel_iou"] - p5b_diff["mean_pixel_iou"]),
            },
        }
        print(
            f"[A3 {key}] elapsed={time.perf_counter() - t_cfg:.1f}s | fp={clean_fp}/200 "
            f"det={a3_loc['detection_rate']['rate']:.4f} F1={a3_loc['mean_pixel_f1']:.4f} pxIoU={a3_loc['mean_pixel_iou']:.4f} "
            f"(bound={a3_loc['mean_resolution_bound_iou']:.4f}) | diff_det={a3_diff['detection_rate']['rate']:.4f} diff_IoU={a3_diff['mean_pixel_iou']:.4f}",
            flush=True,
        )

    doc = {
        "phase": "5c",
        "master_seed": MASTER_SEED,
        "configs": configs_out,
    }
    io_utils.write_json("results_v2/phase5c/a3_benchmark.json", doc, overwrite=True, seed=MASTER_SEED, mode="classical")
    print("PHASE_5C_A3_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()

