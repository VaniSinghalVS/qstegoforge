"""Phase 3a.1: High-power tamper benchmark using real qsf2.scheme (classical mode),
dual ground truths (GT_content and GT_pixel), extra-flag classification, and resolution bound.
"""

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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from qsf2.attacks import (
    attack_blackout,
    attack_copy_move,
    attack_splice,
    attack_telea_inpaint,
    control_gaussian_noise,
    control_jpeg,
    control_lsb_noise,
    control_lsb_strip,
    control_resize_bilinear,
)
from qsf2.crypto import N_BLOCKS, kem_decaps, kem_keygen
from qsf2.metrics import (
    block_coords_list,
    block_ground_truth,
    classify_extra_flags,
    confusion_and_scores,
    expand_blocks_to_pixels,
    lsb_only_miss_stats,
    pixel_changed_any,
    pixel_ground_truth,
    resolution_bound_iou,
    wilson_ci,
)
from qsf2.scheme import embed, verify

MASTER_SEED = 3100
N_CLEAN_SEEDS_PER_IMAGE = 20
N_ATTACK_REPEATS = 10

LOCALIZED_CONDITIONS: list[tuple[str, str]] = [
    ("blackout", "8"),
    ("blackout", "16"),
    ("blackout", "32"),
    ("blackout", "64"),
    ("copy_move", "16"),
    ("copy_move", "32"),
    ("copy_move", "64"),
    ("splice", "16"),
    ("splice", "32"),
    ("splice", "64"),
    ("telea_inpaint", "16"),
    ("telea_inpaint", "32"),
    ("telea_inpaint", "64"),
    ("telea_inpaint_blob", "blob"),
]

CONTROL_CONDITIONS: list[tuple[str, Any]] = [
    ("jpeg_95", 95),
    ("jpeg_75", 75),
    ("gaussian_noise_1", 1.0),
    ("gaussian_noise_4", 4.0),
    ("resize_128", 128),
    ("lsb_noise_0.01", 0.01),
    ("lsb_noise_0.1", 0.1),
    ("lsb_noise_0.5", 0.5),
    ("lsb_strip", None),
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _derived_seed(*parts: Any) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big")


def _run_localized_attack(
    wm: np.ndarray,
    family: str,
    size_label: str,
    rng: np.random.Generator,
    donor_img: np.ndarray,
    donor_label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if family == "blackout":
        return attack_blackout(wm, rng, int(size_label))
    if family == "copy_move":
        return attack_copy_move(wm, rng, int(size_label))
    if family == "splice":
        return attack_splice(wm, rng, int(size_label), donor_img, donor_label)
    if family == "telea_inpaint":
        return attack_telea_inpaint(wm, rng, side=int(size_label), blob=False)
    if family == "telea_inpaint_blob":
        return attack_telea_inpaint(wm, rng, blob=True)
    raise ValueError(f"Unknown localized family: {family}")


def _run_control(wm: np.ndarray, name: str, param: Any, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    if name.startswith("jpeg_"):
        return control_jpeg(wm, rng, int(param))
    if name.startswith("gaussian_noise_"):
        return control_gaussian_noise(wm, rng, float(param))
    if name == "resize_128":
        return control_resize_bilinear(wm, rng, int(param))
    if name.startswith("lsb_noise_"):
        return control_lsb_noise(wm, rng, float(param))
    if name == "lsb_strip":
        return control_lsb_strip(wm, rng)
    raise ValueError(f"Unknown control: {name}")


def _aggregate_gt(records: list[dict[str, Any]], gt_key: str) -> dict[str, Any]:
    n_cases = len(records)
    nonempty = [r for r in records if not r[f"{gt_key}_empty"]]
    n_empty = n_cases - len(nonempty)
    n_nonempty = len(nonempty)

    out: dict[str, Any] = {
        "n_cases": n_cases,
        "n_empty_gt": n_empty,
        "n_nonempty_gt": n_nonempty,
    }
    if n_nonempty > 0:
        det_k = sum(1 for r in nonempty if not r["authentic_global"])
        fa_k = sum(1 for r in nonempty if r["authentic_global"])
        eq_k = sum(1 for r in nonempty if r[f"{gt_key}_exact_eq"])

        out["detection_rate"] = wilson_ci(det_k, n_nonempty)
        out["false_accept_rate"] = wilson_ci(fa_k, n_nonempty)
        out["exact_equality_rate"] = wilson_ci(eq_k, n_nonempty)
        out["mean_block_precision"] = float(np.mean([r[f"{gt_key}_precision"] for r in nonempty]))
        out["mean_block_recall"] = float(np.mean([r[f"{gt_key}_recall"] for r in nonempty]))
        out["mean_block_f1"] = float(np.mean([r[f"{gt_key}_f1"] for r in nonempty]))
        out["mean_block_iou"] = float(np.mean([r[f"{gt_key}_iou"] for r in nonempty]))

        if gt_key == "gt_content":
            out["mean_pixel_iou"] = float(np.mean([r["pixel_iou_content"] for r in nonempty]))
            out["mean_resolution_bound_iou"] = float(np.mean([r["resolution_bound_iou"] for r in nonempty]))
        else:
            miss_total = sum(r["lsb_only_miss_count"] for r in nonempty)
            blk_total = sum(r["gt_pixel_blocks"] for r in nonempty)
            out["lsb_only_miss_count"] = int(miss_total)
            out["gt_pixel_blocks_total"] = int(blk_total)
            out["lsb_only_miss_fraction"] = float(miss_total / blk_total) if blk_total > 0 else 0.0
    else:
        out["detection_rate"] = None
        out["false_accept_rate"] = None
        out["exact_equality_rate"] = None
        out["mean_block_precision"] = None
        out["mean_block_recall"] = None
        out["mean_block_f1"] = None
        out["mean_block_iou"] = None
        if gt_key == "gt_content":
            out["mean_pixel_iou"] = None
            out["mean_resolution_bound_iou"] = None
        else:
            out["lsb_only_miss_count"] = 0
            out["gt_pixel_blocks_total"] = 0
            out["lsb_only_miss_fraction"] = 0.0
    return out


def main() -> None:
    verify_locked.verify_locked()

    manifest_path = REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest_data["entries"]
    assert len(entries) == 50, f"Expected 50 images, got {len(entries)}"

    # Load all 50 images via PIL
    corpus: list[dict[str, Any]] = []
    first_of_domain: set[int] = set()
    seen_domains: set[str] = set()
    for idx, e in enumerate(entries):
        rel_path = e["rel_path"]
        img_path = REPO_ROOT / rel_path
        file_bytes = img_path.read_bytes()
        img_arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
        if e["dataset"] not in seen_domains:
            seen_domains.add(e["dataset"])
            first_of_domain.add(idx)
        corpus.append(
            {
                "index": idx,
                "dataset": e["dataset"],
                "filename": e["filename"],
                "rel_path": rel_path,
                "file_sha256": _sha256_bytes(file_bytes),
                "pixel_sha256": _sha256_bytes(img_arr.tobytes()),
                "img": img_arr,
            }
        )

    # Long-term ML-KEM keypair
    ek, dk = kem_keygen(seed=MASTER_SEED)

    embed_times_ms: list[float] = []
    verify_times_ms: list[float] = []

    # 1. Clean verifications: 50 images x 20 independent embed seeds = 1000
    clean_fp_global = 0
    clean_fp_strict = 0
    clean_flagged_total = 0
    primary_wm: list[dict[str, Any]] = []

    for i, item in enumerate(corpus):
        img = item["img"]
        for k in range(N_CLEAN_SEEDS_PER_IMAGE):
            seed_ik = MASTER_SEED + k * 100 + i
            t0 = time.perf_counter()
            er = embed(img, ek, seed=seed_ik, mode="classical")
            embed_times_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            vr = verify(er.watermarked, dk, er.ct, mode="classical")
            verify_times_ms.append((time.perf_counter() - t1) * 1000.0)

            if not vr.authentic_global:
                clean_fp_global += 1
            if not vr.authentic_strict:
                clean_fp_strict += 1
            clean_flagged_total += vr.n_flagged

            if k == 0:
                K = kem_decaps(dk, er.ct)
                primary_wm.append(
                    {
                        "seed": seed_ik,
                        "watermarked": er.watermarked,
                        "ct": er.ct,
                        "K": K,
                        "wm_pixel_sha256": _sha256_bytes(er.watermarked.tobytes()),
                    }
                )

    clean_summary = {
        "n_images": len(corpus),
        "n_seeds_per_image": N_CLEAN_SEEDS_PER_IMAGE,
        "n_verifications": len(corpus) * N_CLEAN_SEEDS_PER_IMAGE,
        "false_positive_global": wilson_ci(clean_fp_global, len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
        "false_positive_strict": wilson_ci(clean_fp_strict, len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
        "total_flagged_blocks": clean_flagged_total,
    }

    # Output image dir for first image of each domain, repeat 0
    img_out_dir = REPO_ROOT / "results_v2" / "benchmark" / "images" / "phase3a_1"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Localized attacks: 50 x 14 x 10 = 7000
    loc_records: list[dict[str, Any]] = []
    tampered_manifest: list[dict[str, Any]] = []
    extra_flag_totals = {"class_i": 0, "class_ii": 0, "class_iii": 0}
    class_iii_evidence: list[dict[str, Any]] = []

    for i, item in enumerate(corpus):
        wm = primary_wm[i]["watermarked"]
        ct = primary_wm[i]["ct"]
        K = primary_wm[i]["K"]

        for family, size_label in LOCALIZED_CONDITIONS:
            for rep in range(N_ATTACK_REPEATS):
                atk_seed = _derived_seed(MASTER_SEED, i, family, size_label, rep)
                rng = np.random.default_rng(atk_seed)
                donor_idx = (i + 1 + rep) % len(corpus)
                donor_item = corpus[donor_idx]

                atk_img, params = _run_localized_attack(
                    wm, family, size_label, rng, donor_item["img"], donor_item["rel_path"]
                )
                atk_sha = _sha256_bytes(atk_img.tobytes())

                saved_rel = None
                if i in first_of_domain and rep == 0:
                    fname = f"{item['dataset']}_{item['filename'].replace('.png', '')}_{family}_{size_label}_r{rep}.png"
                    out_p = img_out_dir / fname
                    Image.fromarray(atk_img, mode="L").save(out_p)
                    saved_rel = str(out_p.relative_to(REPO_ROOT)).replace("\\", "/")

                tampered_manifest.append(
                    {
                        "kind": "localized",
                        "image_index": i,
                        "rel_path": item["rel_path"],
                        "family": family,
                        "size": size_label,
                        "repeat": rep,
                        "attack_seed": atk_seed,
                        "pixel_sha256": atk_sha,
                        "saved_png": saved_rel,
                    }
                )

                t1 = time.perf_counter()
                vr = verify(atk_img, dk, ct, mode="classical")
                verify_times_ms.append((time.perf_counter() - t1) * 1000.0)

                px_content = pixel_ground_truth(wm, atk_img)
                gt_content = block_ground_truth(px_content)
                px_any = pixel_changed_any(wm, atk_img)
                gt_pixel = block_ground_truth(px_any)

                sc_c = confusion_and_scores(vr.tamper_map, gt_content)
                sc_p = confusion_and_scores(vr.tamper_map, gt_pixel)
                px_sc_c = confusion_and_scores(expand_blocks_to_pixels(vr.tamper_map), px_content)
                res_bound = resolution_bound_iou(px_content, gt_content)
                lsb_miss = lsb_only_miss_stats(vr.tamper_map, gt_pixel)
                ef = classify_extra_flags(vr.tamper_map, gt_content, px_any, K)

                extra_flag_totals["class_i"] += ef["class_i"]
                extra_flag_totals["class_ii"] += ef["class_ii"]
                extra_flag_totals["class_iii"] += ef["class_iii"]
                if ef["class_iii"] > 0:
                    class_iii_evidence.append(
                        {
                            "image_index": i,
                            "rel_path": item["rel_path"],
                            "family": family,
                            "size": size_label,
                            "repeat": rep,
                            "attack_seed": atk_seed,
                            "params": params,
                            "class_iii_blocks": ef["class_iii_blocks"],
                            "flagged_blocks": block_coords_list(vr.tamper_map),
                            "gt_content_blocks": block_coords_list(gt_content),
                            "gt_pixel_blocks": block_coords_list(gt_pixel),
                        }
                    )

                loc_records.append(
                    {
                        "image_index": i,
                        "domain": item["dataset"],
                        "family": family,
                        "size": size_label,
                        "repeat": rep,
                        "authentic_global": vr.authentic_global,
                        "authentic_strict": vr.authentic_strict,
                        "n_flagged": vr.n_flagged,
                        "gt_content_empty": not bool(np.any(gt_content)),
                        "gt_content_exact_eq": sc_c["fp"] == 0 and sc_c["fn"] == 0,
                        "gt_content_precision": sc_c["precision"],
                        "gt_content_recall": sc_c["recall"],
                        "gt_content_f1": sc_c["f1"],
                        "gt_content_iou": sc_c["iou"],
                        "pixel_iou_content": px_sc_c["iou"],
                        "resolution_bound_iou": res_bound,
                        "gt_pixel_empty": not bool(np.any(gt_pixel)),
                        "gt_pixel_exact_eq": sc_p["fp"] == 0 and sc_p["fn"] == 0,
                        "gt_pixel_precision": sc_p["precision"],
                        "gt_pixel_recall": sc_p["recall"],
                        "gt_pixel_f1": sc_p["f1"],
                        "gt_pixel_iou": sc_p["iou"],
                        "lsb_only_miss_count": lsb_miss["lsb_only_miss_count"],
                        "gt_pixel_blocks": lsb_miss["gt_pixel_blocks"],
                    }
                )

    # 3. Controls: 50 x 9 = 450
    ctrl_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, item in enumerate(corpus):
        wm = primary_wm[i]["watermarked"]
        ct = primary_wm[i]["ct"]
        for ctrl_name, ctrl_param in CONTROL_CONDITIONS:
            ctrl_seed = _derived_seed(MASTER_SEED, i, "control", ctrl_name, 0)
            rng = np.random.default_rng(ctrl_seed)
            ctrl_img, _ = _run_control(wm, ctrl_name, ctrl_param, rng)
            ctrl_sha = _sha256_bytes(ctrl_img.tobytes())

            saved_rel = None
            if i in first_of_domain:
                fname = f"{item['dataset']}_{item['filename'].replace('.png', '')}_ctrl_{ctrl_name}.png"
                out_p = img_out_dir / fname
                Image.fromarray(ctrl_img, mode="L").save(out_p)
                saved_rel = str(out_p.relative_to(REPO_ROOT)).replace("\\", "/")

            tampered_manifest.append(
                {
                    "kind": "control",
                    "image_index": i,
                    "rel_path": item["rel_path"],
                    "control": ctrl_name,
                    "attack_seed": ctrl_seed,
                    "pixel_sha256": ctrl_sha,
                    "saved_png": saved_rel,
                }
            )

            t1 = time.perf_counter()
            vr = verify(ctrl_img, dk, ct, mode="classical")
            verify_times_ms.append((time.perf_counter() - t1) * 1000.0)

            gt_c = block_ground_truth(pixel_ground_truth(wm, ctrl_img))
            gt_p = block_ground_truth(pixel_changed_any(wm, ctrl_img))
            ctrl_groups[ctrl_name].append(
                {
                    "authentic_global": vr.authentic_global,
                    "authentic_strict": vr.authentic_strict,
                    "flagged_fraction": float(vr.n_flagged / N_BLOCKS),
                    "gt_content_empty": not bool(np.any(gt_c)),
                    "gt_pixel_empty": not bool(np.any(gt_p)),
                }
            )

    controls_summary: dict[str, Any] = {}
    for ctrl_name, _ in CONTROL_CONDITIONS:
        recs = ctrl_groups[ctrl_name]
        n_c = len(recs)
        controls_summary[ctrl_name] = {
            "n_cases": n_c,
            "n_content_changed": sum(1 for r in recs if not r["gt_content_empty"]),
            "n_pixel_changed": sum(1 for r in recs if not r["gt_pixel_empty"]),
            "authentic_global_rate": wilson_ci(sum(1 for r in recs if r["authentic_global"]), n_c),
            "authentic_strict_rate": wilson_ci(sum(1 for r in recs if r["authentic_strict"]), n_c),
            "mean_flagged_fraction": float(np.mean([r["flagged_fraction"] for r in recs])),
        }

    # Aggregate localized attacks
    by_family_size: dict[str, dict[str, Any]] = {}
    for family, size_label in LOCALIZED_CONDITIONS:
        sub = [r for r in loc_records if r["family"] == family and r["size"] == size_label]
        key = f"{family}_{size_label}"
        by_family_size[key] = {
            "family": family,
            "size": size_label,
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    by_family: dict[str, dict[str, Any]] = {}
    for family in sorted({f for f, _ in LOCALIZED_CONDITIONS}):
        sub = [r for r in loc_records if r["family"] == family]
        by_family[family] = {
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({c["dataset"] for c in corpus}):
        sub = [r for r in loc_records if r["domain"] == dom]
        by_domain[dom] = {
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    overall_agg = {
        "gt_content": _aggregate_gt(loc_records, "gt_content"),
        "gt_pixel": _aggregate_gt(loc_records, "gt_pixel"),
    }

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules, "qiskit was imported!"

    timing_summary = {
        "embed_n": len(embed_times_ms),
        "embed_mean_ms": float(np.mean(embed_times_ms)),
        "embed_sd_ms": float(np.std(embed_times_ms, ddof=1)),
        "verify_n": len(verify_times_ms),
        "verify_mean_ms": float(np.mean(verify_times_ms)),
        "verify_sd_ms": float(np.std(verify_times_ms, ddof=1)),
    }

    corpus_meta = [
        {
            "index": c["index"],
            "dataset": c["dataset"],
            "filename": c["filename"],
            "rel_path": c["rel_path"],
            "file_sha256": c["file_sha256"],
            "pixel_sha256": c["pixel_sha256"],
            "primary_embed_seed": primary_wm[c["index"]]["seed"],
            "primary_wm_pixel_sha256": primary_wm[c["index"]]["wm_pixel_sha256"],
        }
        for c in corpus
    ]

    benchmark_doc = {
        "phase": "3a.1",
        "master_seed": MASTER_SEED,
        "kem_keygen_seed": MASTER_SEED,
        "n_localized_cases": len(loc_records),
        "n_clean_verifications": clean_summary["n_verifications"],
        "n_control_cases": sum(len(v) for v in ctrl_groups.values()),
        "qiskit_imported": "qiskit" in sys.modules or "qiskit_aer" in sys.modules,
        "timing": timing_summary,
        "clean_verification": clean_summary,
        "localized_aggregates": {
            "by_family_size": by_family_size,
            "by_family": by_family,
            "by_domain": by_domain,
            "overall": overall_agg,
        },
        "extra_flag_classification": {
            "totals": extra_flag_totals,
            "class_iii_evidence": class_iii_evidence,
        },
        "controls": controls_summary,
        "corpus": corpus_meta,
        "tampered_manifest": tampered_manifest,
    }

    out_bench = io_utils.write_json(
        "results_v2/phase3a_1/benchmark.json",
        benchmark_doc,
        overwrite=True,
        seed=MASTER_SEED,
        mode="classical",
    )

    summary_doc = {
        "phase": "3a.1",
        "status": "completed" if extra_flag_totals["class_iii"] == 0 else "completed_with_class_iii_fp",
        "benchmark_json": str(out_bench.relative_to(REPO_ROOT)).replace("\\", "/"),
        "n_localized_cases": len(loc_records),
        "n_clean_verifications": clean_summary["n_verifications"],
        "n_control_cases": sum(len(v) for v in ctrl_groups.values()),
        "timing": timing_summary,
        "clean_verification": clean_summary,
        "extra_flag_totals": extra_flag_totals,
        "overall_gt_content": overall_agg["gt_content"],
        "overall_gt_pixel": overall_agg["gt_pixel"],
    }
    io_utils.write_json(
        "results_v2/phase3a_1/phase_summary.json",
        summary_doc,
        overwrite=True,
        seed=MASTER_SEED,
        mode="classical",
    )

    print("PHASE_3A_1_DONE")
    print(f"clean_verifications={clean_summary['n_verifications']} fp_strict={clean_summary['false_positive_strict']['k']}")
    print(f"localized_cases={len(loc_records)} control_cases={benchmark_doc['n_control_cases']}")
    print(f"extra_flags={extra_flag_totals}")
    print(f"timing_embed_mean_ms={timing_summary['embed_mean_ms']:.3f} verify_mean_ms={timing_summary['verify_mean_ms']:.3f}")


if __name__ == "__main__":
    main()

