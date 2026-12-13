"""Phase 4b Task 2: Evaluate hybrid Variants A and B on the 40 real diffusion inpainting edits."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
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
from phase3b.composite import composite, raw_only
from phase4b.adapter import embed_variant, verify_variant
from qsf2.crypto import N_BLOCKS, kem_keygen, sig_keygen
from qsf2.metrics import (
    block_ground_truth,
    confusion_and_scores,
    pixel_changed_any,
    wilson_ci,
)

MANIFEST_DEFAULT = REPO_ROOT / "results_v2" / "phase3b" / "diffusion_manifest.json"
KEM_SEED = 8100
SIG_SEED = 8100 + 1
EMBED_SEEDS = [8101, 8102, 8103]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_and_load_manifest(manifest_path: Path, repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Verify file and pixel SHA-256 of every edit in diffusion_manifest.json; raise on any mismatch."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if doc.get("missing_count", 0) != 0 or doc.get("validation_error_count", 0) != 0:
        raise ValueError("Diffusion manifest has missing edits or validation errors")
    edits = doc["validated_edits"]
    if len(edits) != 40:
        raise ValueError(f"Expected 40 validated edits, got {len(edits)}")

    loaded: list[dict[str, Any]] = []
    for e in edits:
        raw_p = repo_root / e["raw_rel_path"]
        mask_p = repo_root / e["mask_rel_path"]
        if not raw_p.exists() or not mask_p.exists():
            raise FileNotFoundError(f"Missing diffusion file for {e['tag']}")

        raw_file_sha = _sha256_bytes(raw_p.read_bytes())
        mask_file_sha = _sha256_bytes(mask_p.read_bytes())
        if raw_file_sha != e["raw_file_sha256"]:
            raise ValueError(f"raw_file_sha256 mismatch for {e['tag']}: {raw_file_sha} != {e['raw_file_sha256']}")
        if mask_file_sha != e["mask_file_sha256"]:
            raise ValueError(f"mask_file_sha256 mismatch for {e['tag']}: {mask_file_sha} != {e['mask_file_sha256']}")

        raw_arr = np.asarray(Image.open(raw_p).convert("L"), dtype=np.uint8)
        mask_arr = np.asarray(Image.open(mask_p).convert("L"), dtype=np.uint8)
        raw_px_sha = _sha256_bytes(raw_arr.tobytes())
        mask_px_sha = _sha256_bytes(mask_arr.tobytes())
        if raw_px_sha != e["raw_pixel_sha256"]:
            raise ValueError(f"raw_pixel_sha256 mismatch for {e['tag']}: {raw_px_sha} != {e['raw_pixel_sha256']}")
        if mask_px_sha != e["mask_pixel_sha256"]:
            raise ValueError(f"mask_pixel_sha256 mismatch for {e['tag']}: {mask_px_sha} != {e['mask_pixel_sha256']}")

        orig_p = repo_root / e["image"]
        orig_arr = np.asarray(Image.open(orig_p).convert("L"), dtype=np.uint8)

        loaded.append(
            {
                **e,
                "raw_arr": raw_arr,
                "mask_arr": mask_arr,
                "orig_arr": orig_arr,
            }
        )
    return loaded


def main() -> None:
    verify_locked.verify_locked()

    edits = verify_and_load_manifest(MANIFEST_DEFAULT, REPO_ROOT)
    ek, dk = kem_keygen(seed=KEM_SEED)
    pk, sk = sig_keygen(seed=SIG_SEED)

    # Group edits by image rel_path so each image is embedded once per (variant, seed)
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in edits:
        by_image[e["image"]].append(e)
    assert len(by_image) == 20

    # Raw vs original pixel-change stats (per edit, independent of watermark)
    raw_vs_orig_stats: list[dict[str, Any]] = []
    for e in edits:
        mask_bool = e["mask_arr"] == 255
        changed = e["raw_arr"] != e["orig_arr"]
        inside_chg = int(np.sum(changed & mask_bool))
        outside_chg = int(np.sum(changed & ~mask_bool))
        inside_tot = int(np.sum(mask_bool))
        outside_tot = int(np.sum(~mask_bool))
        raw_vs_orig_stats.append(
            {
                "tag": e["tag"],
                "image": e["image"],
                "domain": e["domain"],
                "size": int(e["size"]),
                "inside_mask_total": inside_tot,
                "inside_mask_changed": inside_chg,
                "outside_mask_total": outside_tot,
                "outside_mask_changed": outside_chg,
                "outside_mask_changed_fraction": float(outside_chg / outside_tot),
            }
        )

    eval_rows: list[dict[str, Any]] = []
    for img_rel, img_edits in by_image.items():
        orig = img_edits[0]["orig_arr"]
        for variant in ("A", "B"):
            for seed in EMBED_SEEDS:
                er = embed_variant(variant, orig, ek=ek, sk=sk, seed=seed)
                wm = er.watermarked
                for e in img_edits:
                    comp_img = composite(wm, e["raw_arr"], e["mask_arr"])
                    raw_img = raw_only(e["raw_arr"])

                    for mode_name, cand in (("composited", comp_img), ("raw_only", raw_img)):
                        vr = verify_variant(variant, cand, dk=dk, pk=pk)
                        gt_px = block_ground_truth(pixel_changed_any(wm, cand))
                        sc = confusion_and_scores(vr.tamper_map, gt_px)
                        exact_eq = (sc["fp"] == 0 and sc["fn"] == 0)
                        flagged_frac = float(vr.n_flagged / N_BLOCKS)
                        detected = not vr.authentic_strict

                        eval_rows.append(
                            {
                                "tag": e["tag"],
                                "image": img_rel,
                                "domain": e["domain"],
                                "size": int(e["size"]),
                                "variant": variant,
                                "embed_seed": seed,
                                "mode": mode_name,
                                "authentic_strict": vr.authentic_strict,
                                "detected": detected,
                                "sig_valid": vr.sig_valid,
                                "framing_ok": vr.framing_ok,
                                "n_flagged": vr.n_flagged,
                                "flagged_fraction": flagged_frac,
                                "gt_pixel_blocks": int(np.sum(gt_px)),
                                "exact_eq": exact_eq,
                                "block_precision": sc["precision"],
                                "block_recall": sc["recall"],
                                "block_f1": sc["f1"],
                                "block_iou": sc["iou"],
                            }
                        )

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules

    # Aggregate per (variant, mode, size)
    aggregates: dict[str, Any] = {}
    for variant in ("A", "B"):
        for mode_name in ("composited", "raw_only"):
            for size in (64, 128):
                sub = [
                    r for r in eval_rows
                    if r["variant"] == variant and r["mode"] == mode_name and r["size"] == size
                ]
                n = len(sub)
                det_k = sum(1 for r in sub if r["detected"])
                entry: dict[str, Any] = {
                    "variant": variant,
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
                aggregates[f"{variant}_{mode_name}_{size}"] = entry

    raw_vs_orig_agg: dict[str, Any] = {}
    for size in (64, 128):
        sub = [s for s in raw_vs_orig_stats if s["size"] == size]
        raw_vs_orig_agg[str(size)] = {
            "n_edits": len(sub),
            "inside_mask_changed_mean": float(np.mean([s["inside_mask_changed"] for s in sub])),
            "outside_mask_changed_mean": float(np.mean([s["outside_mask_changed"] for s in sub])),
            "outside_mask_changed_min": int(np.min([s["outside_mask_changed"] for s in sub])),
            "outside_mask_changed_max": int(np.max([s["outside_mask_changed"] for s in sub])),
            "outside_mask_changed_fraction_mean": float(np.mean([s["outside_mask_changed_fraction"] for s in sub])),
        }

    # Write per-edit CSV
    csv_path = REPO_ROOT / "results_v2" / "phase4b" / "diffusion_per_edit.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(eval_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(eval_rows)

    doc = {
        "phase": "4b",
        "kem_seed": KEM_SEED,
        "sig_seed": SIG_SEED,
        "embed_seeds": EMBED_SEEDS,
        "n_validated_edits": len(edits),
        "n_total_evaluations": len(eval_rows),
        "aggregates_by_variant_mode_size": aggregates,
        "raw_vs_original_pixel_changes": {
            "by_size": raw_vs_orig_agg,
            "per_edit": raw_vs_orig_stats,
        },
        "per_edit_csv": "results_v2/phase4b/diffusion_per_edit.csv",
    }
    io_utils.write_json("results_v2/phase4b/diffusion.json", doc, overwrite=True, seed=KEM_SEED, mode="classical")

    print("PHASE_4B_DIFFUSION_DONE")
    for k, v in aggregates.items():
        det = v["detection_rate"]
        if v["mode"] == "composited":
            eq = v["exact_equality_rate"]
            print(
                f"{k:22s} | n={v['n_evals']} det={det['rate']:.4f}[{det['ci_low']:.4f},{det['ci_high']:.4f}] "
                f"eq={eq['rate']:.4f} F1={v['mean_block_f1']:.4f} IoU={v['mean_block_iou']:.4f} flag_frac={v['mean_flagged_fraction']:.4f}"
            )
        else:
            print(
                f"{k:22s} | n={v['n_evals']} det={det['rate']:.4f}[{det['ci_low']:.4f},{det['ci_high']:.4f}] "
                f"flag_frac={v['mean_flagged_fraction']:.4f}"
            )
    for sz, st in raw_vs_orig_agg.items():
        print(
            f"raw_vs_orig size={sz}: inside_chg_mean={st['inside_mask_changed_mean']:.1f}, "
            f"outside_chg_mean={st['outside_mask_changed_mean']:.1f} (min={st['outside_mask_changed_min']}, max={st['outside_mask_changed_max']}, frac={st['outside_mask_changed_fraction_mean']:.4f})"
        )


if __name__ == "__main__":
    main()

