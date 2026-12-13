"""Phase 4c Task 3: Evaluate Variant A2 on the 40 real diffusion inpainting edits."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from phase3b.composite import composite, raw_only
from phase4b.run_diffusion import EMBED_SEEDS, KEM_SEED, MANIFEST_DEFAULT, SIG_SEED, verify_and_load_manifest
from phase4c.adapter_a2 import embed_any, verify_any
from qsf2.crypto import N_BLOCKS, sig_keygen
from qsf2.metrics import block_ground_truth, confusion_and_scores, pixel_changed_any, wilson_ci


def main() -> None:
    verify_locked.verify_locked()

    edits = verify_and_load_manifest(MANIFEST_DEFAULT, REPO_ROOT)
    p4b_diff = json.loads((REPO_ROOT / "results_v2" / "phase4b" / "diffusion.json").read_text(encoding="utf-8"))

    pk, sk = sig_keygen(seed=SIG_SEED)

    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in edits:
        by_image[e["image"]].append(e)
    assert len(by_image) == 20

    eval_rows: list[dict[str, Any]] = []
    for img_rel, img_edits in by_image.items():
        orig = img_edits[0]["orig_arr"]
        for seed in EMBED_SEEDS:
            er = embed_any("A2", orig, sk=sk, seed=seed)
            wm = er.watermarked
            for e in img_edits:
                comp_img = composite(wm, e["raw_arr"], e["mask_arr"])
                raw_img = raw_only(e["raw_arr"])
                for mode_name, cand in (("composited", comp_img), ("raw_only", raw_img)):
                    vr = verify_any("A2", cand, pk=pk)
                    gt_px = block_ground_truth(pixel_changed_any(wm, cand))
                    sc = confusion_and_scores(vr.tamper_map, gt_px)
                    eval_rows.append(
                        {
                            "tag": e["tag"],
                            "image": img_rel,
                            "domain": e["domain"],
                            "size": int(e["size"]),
                            "variant": "A2",
                            "embed_seed": seed,
                            "mode": mode_name,
                            "authentic_strict": vr.authentic_strict,
                            "detected": not vr.authentic_strict,
                            "sig_valid": vr.sig_valid,
                            "framing_ok": vr.framing_ok,
                            "n_flagged": vr.n_flagged,
                            "flagged_fraction": float(vr.n_flagged / N_BLOCKS),
                            "gt_pixel_blocks": int(np.sum(gt_px)),
                            "exact_eq": sc["fp"] == 0 and sc["fn"] == 0,
                            "block_precision": sc["precision"],
                            "block_recall": sc["recall"],
                            "block_f1": sc["f1"],
                            "block_iou": sc["iou"],
                        }
                    )

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules

    aggregates_a2: dict[str, Any] = {}
    for mode_name in ("composited", "raw_only"):
        for size in (64, 128):
            sub = [r for r in eval_rows if r["mode"] == mode_name and r["size"] == size]
            n = len(sub)
            det_k = sum(1 for r in sub if r["detected"])
            entry: dict[str, Any] = {
                "variant": "A2",
                "mode": mode_name,
                "size": size,
                "n_evals": n,
                "detection_rate": wilson_ci(det_k, n),
                "mean_flagged_fraction": float(np.mean([r["flagged_fraction"] for r in sub])),
            }
            if mode_name == "composited":
                eq_k = sum(1 for r in sub if r["exact_eq"])
                entry["exact_equality_rate"] = wilson_ci(eq_k, n)
                entry["mean_block_f1"] = float(np.mean([r["block_f1"] for r in sub]))
                entry["mean_block_iou"] = float(np.mean([r["block_iou"] for r in sub]))
            aggregates_a2[f"A2_{mode_name}_{size}"] = entry

    csv_path = REPO_ROOT / "results_v2" / "phase4c" / "diffusion_per_edit_a2.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)

    doc = {
        "phase": "4c",
        "sig_seed": SIG_SEED,
        "embed_seeds": EMBED_SEEDS,
        "n_validated_edits": len(edits),
        "n_total_evaluations": len(eval_rows),
        "aggregates_a2": aggregates_a2,
        "phase4b_reference_A_B": p4b_diff["aggregates_by_variant_mode_size"],
        "per_edit_csv": "results_v2/phase4c/diffusion_per_edit_a2.csv",
    }
    io_utils.write_json("results_v2/phase4c/diffusion_a2.json", doc, overwrite=True, seed=KEM_SEED, mode="classical")

    print("PHASE_4C_DIFFUSION_A2_DONE")
    for k, v in aggregates_a2.items():
        det = v["detection_rate"]
        if v["mode"] == "composited":
            print(
                f"{k:22s} | n={v['n_evals']} det={det['rate']:.4f}[{det['ci_low']:.4f},{det['ci_high']:.4f}] "
                f"eq={v['exact_equality_rate']['rate']:.4f} F1={v['mean_block_f1']:.4f} IoU={v['mean_block_iou']:.4f} flag_frac={v['mean_flagged_fraction']:.4f}"
            )
        else:
            print(f"{k:22s} | n={v['n_evals']} det={det['rate']:.4f}[{det['ci_low']:.4f},{det['ci_high']:.4f}] flag_frac={v['mean_flagged_fraction']:.4f}")


if __name__ == "__main__":
    main()

