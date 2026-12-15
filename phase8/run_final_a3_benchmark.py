"""Phase 8 Task 1: Final A3 (s=16, d=32) benchmark, paired comparison vs A2 & Phase 2.1,
120 composited + 120 raw_only diffusion evaluations, and 50-image capacity/PSNR/SSIM.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from phase3a_1.run_phase3a_1 import (
    CONTROL_CONDITIONS,
    LOCALIZED_CONDITIONS,
    MASTER_SEED,
    N_ATTACK_REPEATS,
    N_CLEAN_SEEDS_PER_IMAGE,
    _derived_seed,
    _run_control,
    _run_localized_attack,
    _sha256_bytes,
)
from phase3b.composite import composite, raw_only
from phase4b.run_benchmark import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    SIG_KEYGEN_SEED,
    _aggregate_gt,
    _bootstrap_mean_diff,
)
from phase4b.run_diffusion import EMBED_SEEDS, MANIFEST_DEFAULT, SIG_SEED, verify_and_load_manifest
from phase4c.adapter_a2 import HybridVerifyResult, embed_any, verify_any
from phase4c.run_benchmark_a2 import _load_corpus
from phase4c.run_measure_a2 import _summarize
from qsf2.a3 import embed_A3, verify_A3
from qsf2.crypto import N_BLOCKS, sig_keygen
from qsf2.hybrid import A_SITES_PER_BLOCK, A_TOTAL_SITES
from qsf2.hybrid_a2 import A2_TOTAL_DATA_BITS
from qsf2.metrics import (
    block_coords_list,
    block_ground_truth,
    confusion_and_scores,
    expand_blocks_to_pixels,
    lsb_only_miss_stats,
    pixel_changed_any,
    pixel_ground_truth,
    resolution_bound_iou,
    wilson_ci,
)


def _verify_a3_adapter(img: np.ndarray, pk: bytes) -> HybridVerifyResult:
    res = verify_A3(img, 16, 32, pk)
    return HybridVerifyResult(
        variant="A3-s16-d32",
        authentic_global=bool(res["authentic_strict"]),
        authentic_strict=bool(res["authentic_strict"]),
        tamper_map=res["tamper_map"],
        mismatch_counts=res["mismatch_counts"],
        tamper_score=res["tamper_score"],
        n_flagged=int(res["n_flagged"]),
        dbit_mismatch_total=0,
        sig_valid=bool(res["sig_valid"]),
        framing_ok=bool(res["framing_ok"]),
        flagged_blocks=list(res["flagged_blocks"]),
        corrupted_info=dict(res["corrupted_info"]),
    )


def _eval_case(
    scheme_tag: str,
    wm: np.ndarray,
    atk_img: np.ndarray,
    pk: bytes,
    item: dict[str, Any],
    family: str,
    size_label: str,
    rep: int,
    atk_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    t1 = time.perf_counter()
    if scheme_tag == "A3":
        vr = _verify_a3_adapter(atk_img, pk=pk)
    else:
        vr = verify_any("A2", atk_img, pk=pk)
    v_ms = (time.perf_counter() - t1) * 1000.0

    px_content = pixel_ground_truth(wm, atk_img)
    gt_content = block_ground_truth(px_content)
    px_any = pixel_changed_any(wm, atk_img)
    gt_pixel = block_ground_truth(px_any)

    sc_c = confusion_and_scores(vr.tamper_map, gt_content)
    sc_p = confusion_and_scores(vr.tamper_map, gt_pixel)
    px_sc_c = confusion_and_scores(expand_blocks_to_pixels(vr.tamper_map), px_content)
    res_bound = resolution_bound_iou(px_content, gt_content)
    lsb_miss = lsb_only_miss_stats(vr.tamper_map, gt_pixel)

    extra_beyond_px = vr.tamper_map & ~gt_pixel
    n_extra_blocks = int(np.sum(extra_beyond_px))

    ef_info: dict[str, Any] = {
        "class_ii_cred_only_cases": 0,
        "class_iii_true_fp_cases": 0,
        "class_iii_true_fp_blocks": 0,
        "cross_block_false_flags": n_extra_blocks,
        "class_iii_evidence": None,
    }
    if vr.n_flagged == 0 and (not vr.authentic_strict) and bool(np.any(gt_pixel)):
        ef_info["class_ii_cred_only_cases"] = 1
    elif n_extra_blocks > 0:
        ef_info["class_iii_true_fp_cases"] = 1
        ef_info["class_iii_true_fp_blocks"] = n_extra_blocks
        ef_info["class_iii_evidence"] = {
            "variant": scheme_tag,
            "image_index": item["index"],
            "rel_path": item["rel_path"],
            "family": family,
            "size": size_label,
            "repeat": rep,
            "attack_seed": atk_seed,
            "extra_blocks": block_coords_list(extra_beyond_px),
            "flagged_blocks": block_coords_list(vr.tamper_map),
            "gt_pixel_blocks": block_coords_list(gt_pixel),
        }

    rec = {
        "image_index": item["index"],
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
    return rec, ef_info, v_ms


def _run_capacity_and_quality(corpus: list[dict[str, Any]], pk: bytes, sk: bytes) -> dict[str, Any]:
    per_image: list[dict[str, Any]] = []
    for item in corpus:
        i = item["index"]
        img = item["img"]
        seed_i = MASTER_SEED + i
        t0 = time.perf_counter()
        er = embed_A3(img, 16, 32, sk, seed=seed_i)
        e_ms = (time.perf_counter() - t0) * 1000.0
        wm = er["watermarked"]

        t1 = time.perf_counter()
        vr = verify_A3(wm, 16, 32, pk)
        v_ms = (time.perf_counter() - t1) * 1000.0
        assert vr["authentic_strict"] is True

        per_image.append(
            {
                "index": i,
                "dataset": item["dataset"],
                "filename": item["filename"],
                "rel_path": item["rel_path"],
                "seed": seed_i,
                "psnr": float(peak_signal_noise_ratio(img, wm, data_range=255)),
                "ssim": float(structural_similarity(img, wm, data_range=255)),
                "pixels_changed": int(np.sum(wm != img)),
                "embed_ms": e_ms,
                "verify_ms": v_ms,
            }
        )

    return {
        "bits_used": A2_TOTAL_DATA_BITS,
        "sites_total": A_TOTAL_SITES,
        "bits_per_block": A_SITES_PER_BLOCK,
        "fraction_pixels_carrying_data": float(A2_TOTAL_DATA_BITS / (256 * 256)),
        "fraction_pixels_sites": float(A_TOTAL_SITES / (256 * 256)),
        "psnr": _summarize([r["psnr"] for r in per_image]),
        "ssim": _summarize([r["ssim"] for r in per_image]),
        "pixels_changed": _summarize([float(r["pixels_changed"]) for r in per_image]),
        "embed_ms": _summarize([r["embed_ms"] for r in per_image]),
        "verify_ms": _summarize([r["verify_ms"] for r in per_image]),
    }


def _run_diffusion_a3() -> dict[str, Any]:
    edits = verify_and_load_manifest(MANIFEST_DEFAULT, REPO_ROOT)
    pk, sk = sig_keygen(seed=SIG_SEED)

    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in edits:
        by_image[e["image"]].append(e)
    assert len(by_image) == 20

    eval_rows: list[dict[str, Any]] = []
    for img_rel, img_edits in by_image.items():
        orig = img_edits[0]["orig_arr"]
        for seed in EMBED_SEEDS:
            er = embed_A3(orig, 16, 32, sk, seed=seed)
            wm = er["watermarked"]
            for e in img_edits:
                comp_img = composite(wm, e["raw_arr"], e["mask_arr"])
                raw_img = raw_only(e["raw_arr"])
                for mode_name, cand in (("composited", comp_img), ("raw_only", raw_img)):
                    vr = verify_A3(cand, 16, 32, pk)
                    gt_px = block_ground_truth(pixel_changed_any(wm, cand))
                    sc = confusion_and_scores(vr["tamper_map"], gt_px)
                    eval_rows.append(
                        {
                            "tag": e["tag"],
                            "image": img_rel,
                            "domain": e["domain"],
                            "size": int(e["size"]),
                            "variant": "A3",
                            "embed_seed": seed,
                            "mode": mode_name,
                            "authentic_strict": bool(vr["authentic_strict"]),
                            "detected": not bool(vr["authentic_strict"]),
                            "sig_valid": bool(vr["sig_valid"]),
                            "framing_ok": bool(vr["framing_ok"]),
                            "pad_ok": bool(vr["pad_ok"]),
                            "n_flagged": int(vr["n_flagged"]),
                            "flagged_fraction": float(int(vr["n_flagged"]) / N_BLOCKS),
                            "gt_pixel_blocks": int(np.sum(gt_px)),
                            "exact_eq": sc["fp"] == 0 and sc["fn"] == 0,
                            "block_precision": sc["precision"],
                            "block_recall": sc["recall"],
                            "block_f1": sc["f1"],
                            "block_iou": sc["iou"],
                        }
                    )

    aggregates: dict[str, Any] = {}
    for mode_name in ("composited", "raw_only"):
        for size in (64, 128):
            sub = [r for r in eval_rows if r["mode"] == mode_name and r["size"] == size]
            n = len(sub)
            det_k = sum(1 for r in sub if r["detected"])
            entry: dict[str, Any] = {
                "variant": "A3",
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
            aggregates[f"A3_{mode_name}_{size}"] = entry

    return {
        "sig_seed": SIG_SEED,
        "embed_seeds": EMBED_SEEDS,
        "n_validated_edits": len(edits),
        "n_total_evaluations": len(eval_rows),
        "aggregates": aggregates,
    }


def main() -> None:
    verify_locked.verify_locked()

    corpus = _load_corpus()
    p3a1 = json.loads((REPO_ROOT / "results_v2" / "phase3a_1" / "benchmark.json").read_text(encoding="utf-8"))
    p4c_a2 = json.loads((REPO_ROOT / "results_v2" / "phase4c" / "benchmark_A2.json").read_text(encoding="utf-8"))

    pk, sk = sig_keygen(seed=SIG_KEYGEN_SEED)

    # 1. Capacity and quality (50 images)
    capacity_quality = _run_capacity_and_quality(corpus, pk, sk)
    print(f"Capacity/quality done: PSNR mean={capacity_quality['psnr']['mean']:.4f} dB", flush=True)

    # 2. Clean verifications for A3 (1,000) + primary watermarks for A3 and A2
    embed_ms_a3: list[float] = []
    verify_ms_a3: list[float] = []
    clean_fp_global = 0
    clean_fp_strict = 0
    clean_flagged_total = 0
    primary_wm: dict[str, list[dict[str, Any]]] = {"A3": [], "A2": []}

    print("Starting A3 clean verifications (1000)...", flush=True)
    for i, item in enumerate(corpus):
        img = item["img"]
        for k in range(N_CLEAN_SEEDS_PER_IMAGE):
            seed_ik = MASTER_SEED + k * 100 + i
            t0 = time.perf_counter()
            er_a3 = embed_A3(img, 16, 32, sk, seed=seed_ik)
            embed_ms_a3.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            vr_a3 = _verify_a3_adapter(er_a3["watermarked"], pk=pk)
            verify_ms_a3.append((time.perf_counter() - t1) * 1000.0)

            if not vr_a3.authentic_global:
                clean_fp_global += 1
            if not vr_a3.authentic_strict:
                clean_fp_strict += 1
            clean_flagged_total += vr_a3.n_flagged

            if k == 0:
                primary_wm["A3"].append(
                    {
                        "seed": seed_ik,
                        "watermarked": er_a3["watermarked"],
                        "wm_pixel_sha256": _sha256_bytes(er_a3["watermarked"].tobytes()),
                    }
                )
                primary_wm["A2"].append({"watermarked": embed_any("A2", img, sk=sk, seed=seed_ik).watermarked})

    clean_summary = {
        "n_images": len(corpus),
        "n_seeds_per_image": N_CLEAN_SEEDS_PER_IMAGE,
        "n_verifications": len(corpus) * N_CLEAN_SEEDS_PER_IMAGE,
        "false_positive_global": wilson_ci(clean_fp_global, len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
        "false_positive_strict": wilson_ci(clean_fp_strict, len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
        "total_flagged_blocks": clean_flagged_total,
    }
    print(f"A3 clean done: fp_strict={clean_fp_strict}/1000", flush=True)

    # 3. Localized attacks (7,000 cases): evaluate A3 and A2 for paired comparison
    loc_records_a3: list[dict[str, Any]] = []
    loc_records_a2: list[dict[str, Any]] = []
    ef_totals = {
        "class_ii_cred_only_cases": 0,
        "class_iii_true_fp_cases": 0,
        "class_iii_true_fp_blocks": 0,
        "cross_block_false_flags": 0,
    }
    class_iii_ev: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    case_counter = 0

    for i, item in enumerate(corpus):
        wm_a3 = primary_wm["A3"][i]["watermarked"]
        wm_a2 = primary_wm["A2"][i]["watermarked"]

        for family, size_label in LOCALIZED_CONDITIONS:
            for rep in range(N_ATTACK_REPEATS):
                atk_seed = _derived_seed(MASTER_SEED, i, family, size_label, rep)
                donor_item = corpus[(i + 1 + rep) % len(corpus)]

                atk_a3, _ = _run_localized_attack(
                    wm_a3, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )
                atk_a2, _ = _run_localized_attack(
                    wm_a2, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )

                rec_a3, ef_a3, ms_a3 = _eval_case("A3", wm_a3, atk_a3, pk, item, family, size_label, rep, atk_seed)
                rec_a2, _, _ = _eval_case("A2", wm_a2, atk_a2, pk, item, family, size_label, rep, atk_seed)

                verify_ms_a3.append(ms_a3)
                loc_records_a3.append(rec_a3)
                loc_records_a2.append(rec_a2)

                ef_totals["class_ii_cred_only_cases"] += ef_a3["class_ii_cred_only_cases"]
                ef_totals["class_iii_true_fp_cases"] += ef_a3["class_iii_true_fp_cases"]
                ef_totals["class_iii_true_fp_blocks"] += ef_a3["class_iii_true_fp_blocks"]
                ef_totals["cross_block_false_flags"] += ef_a3["cross_block_false_flags"]
                if ef_a3["class_iii_evidence"] is not None:
                    class_iii_ev.append(ef_a3["class_iii_evidence"])

                case_counter += 1
                if case_counter % 500 == 0 or case_counter == 7000:
                    elapsed = time.perf_counter() - t_start
                    eta = (7000 - case_counter) / (case_counter / elapsed)
                    print(f"[{case_counter}/7000] elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)

    # 4. Controls for A3 (50 x 9 = 450)
    ctrl_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, item in enumerate(corpus):
        wm_a3 = primary_wm["A3"][i]["watermarked"]
        for ctrl_name, ctrl_param in CONTROL_CONDITIONS:
            ctrl_seed = _derived_seed(MASTER_SEED, i, "control", ctrl_name, 0)
            ctrl_img, _ = _run_control(wm_a3, ctrl_name, ctrl_param, np.random.default_rng(ctrl_seed))
            t1 = time.perf_counter()
            vr = _verify_a3_adapter(ctrl_img, pk=pk)
            verify_ms_a3.append((time.perf_counter() - t1) * 1000.0)
            gt_c = block_ground_truth(pixel_ground_truth(wm_a3, ctrl_img))
            gt_p = block_ground_truth(pixel_changed_any(wm_a3, ctrl_img))
            ctrl_groups[ctrl_name].append(
                {
                    "authentic_global": vr.authentic_global,
                    "authentic_strict": vr.authentic_strict,
                    "flagged_fraction": float(vr.n_flagged / N_BLOCKS),
                    "gt_content_empty": not bool(np.any(gt_c)),
                    "gt_pixel_empty": not bool(np.any(gt_p)),
                }
            )

    # 5. Diffusion (120 composited + 120 raw_only)
    diffusion_a3 = _run_diffusion_a3()
    print("A3 diffusion done (120 composited + 120 raw_only)", flush=True)

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules

    # Aggregate localized results
    by_family_size: dict[str, dict[str, Any]] = {}
    for family, size_label in LOCALIZED_CONDITIONS:
        sub = [r for r in loc_records_a3 if r["family"] == family and r["size"] == size_label]
        by_family_size[f"{family}_{size_label}"] = {
            "family": family,
            "size": size_label,
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    by_family: dict[str, dict[str, Any]] = {}
    for family in sorted({f for f, _ in LOCALIZED_CONDITIONS}):
        sub = [r for r in loc_records_a3 if r["family"] == family]
        by_family[family] = {
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({c["dataset"] for c in corpus}):
        sub = [r for r in loc_records_a3 if r["domain"] == dom]
        by_domain[dom] = {
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    overall_a3 = {
        "gt_content": _aggregate_gt(loc_records_a3, "gt_content"),
        "gt_pixel": _aggregate_gt(loc_records_a3, "gt_pixel"),
    }

    gt_p_nonempty = [r for r in loc_records_a3 if not r["gt_pixel_empty"]]
    miss_cases = sum(1 for r in gt_p_nonempty if r["authentic_strict"])
    lsb_miss_case = {
        "variant": "A3",
        "missed_cases": miss_cases,
        "total_gt_pixel_nonempty_cases": len(gt_p_nonempty),
        "wilson_95": wilson_ci(miss_cases, len(gt_p_nonempty)),
        "phase3a1_gt_pixel_false_accept_rate": p3a1["localized_aggregates"]["overall"]["gt_pixel"]["false_accept_rate"],
    }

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

    timing_a3 = {
        "embed_n": len(embed_ms_a3),
        "embed_mean_ms": float(np.mean(embed_ms_a3)),
        "embed_sd_ms": float(np.std(embed_ms_a3, ddof=1)),
        "verify_n": len(verify_ms_a3),
        "verify_mean_ms": float(np.mean(verify_ms_a3)),
        "verify_sd_ms": float(np.std(verify_ms_a3, ddof=1)),
    }

    # Paired comparison A3 vs A2
    agree_all = sum(
        1 for rx, ry in zip(loc_records_a3, loc_records_a2) if (not rx["authentic_strict"]) == (not ry["authentic_strict"])
    )
    idx_c = [
        k
        for k, (rx, ry) in enumerate(zip(loc_records_a3, loc_records_a2))
        if (not rx["gt_content_empty"]) and (not ry["gt_content_empty"])
    ]
    agree_c = sum(
        1 for k in idx_c if (not loc_records_a3[k]["authentic_strict"]) == (not loc_records_a2[k]["authentic_strict"])
    )
    f1_c = np.array([loc_records_a3[k]["gt_content_f1"] - loc_records_a2[k]["gt_content_f1"] for k in idx_c], dtype=np.float64)
    f1_p = np.array([rx["gt_pixel_f1"] - ry["gt_pixel_f1"] for rx, ry in zip(loc_records_a3, loc_records_a2)], dtype=np.float64)
    paired_a3_vs_a2 = {
        "comparison": "A3_minus_A2",
        "detection_agreement_all": wilson_ci(agree_all, 7000),
        "detection_agreement_gt_content_nonempty": wilson_ci(agree_c, len(idx_c)),
        "block_f1_diff_gt_content": _bootstrap_mean_diff(f1_c, BOOTSTRAP_SEED + 300, BOOTSTRAP_RESAMPLES),
        "block_f1_diff_gt_pixel": _bootstrap_mean_diff(f1_p, BOOTSTRAP_SEED + 301, BOOTSTRAP_RESAMPLES),
    }

    def _scheme_row(name: str, src: dict[str, Any]) -> dict[str, Any]:
        return {
            "scheme": name,
            "clean_fp_strict": src["clean_verification"]["false_positive_strict"],
            "embed_mean_ms": src["timing"]["embed_mean_ms"],
            "verify_mean_ms": src["timing"]["verify_mean_ms"],
            "gt_content": src["localized_aggregates"]["overall"]["gt_content"],
            "gt_pixel": src["localized_aggregates"]["overall"]["gt_pixel"],
        }

    corpus_meta = [
        {
            "index": c["index"],
            "dataset": c["dataset"],
            "filename": c["filename"],
            "rel_path": c["rel_path"],
            "file_sha256": c["file_sha256"],
            "pixel_sha256": c["pixel_sha256"],
            "primary_embed_seed": primary_wm["A3"][c["index"]]["seed"],
            "primary_wm_pixel_sha256": primary_wm["A3"][c["index"]]["wm_pixel_sha256"],
        }
        for c in corpus
    ]

    doc = {
        "phase": "8_final",
        "variant": "A3-s16-d32",
        "s": 16,
        "d": 32,
        "master_seed": MASTER_SEED,
        "sig_keygen_seed": SIG_KEYGEN_SEED,
        "n_localized_cases": len(loc_records_a3),
        "n_clean_verifications": clean_summary["n_verifications"],
        "n_control_cases": sum(len(v) for v in ctrl_groups.values()),
        "qiskit_imported": "qiskit" in sys.modules or "qiskit_aer" in sys.modules,
        "capacity_quality": capacity_quality,
        "timing": timing_a3,
        "clean_verification": clean_summary,
        "localized_aggregates": {
            "by_family_size": by_family_size,
            "by_family": by_family,
            "by_domain": by_domain,
            "overall": overall_a3,
        },
        "lsb_only_miss_case_rate": lsb_miss_case,
        "extra_flags_beyond_gt_pixel": {
            "totals": ef_totals,
            "class_iii_evidence": class_iii_ev,
        },
        "controls": controls_summary,
        "paired_A3_vs_A2": paired_a3_vs_a2,
        "comparison_to_prior_schemes": {
            "phase2_1_phase3a1": _scheme_row("Phase 2.1", p3a1),
            "hybrid_A2": _scheme_row("Hybrid A2 (own-block digest)", p4c_a2),
            "final_A3_16_32": {
                "scheme": "Final A3 (s=16, d=32)",
                "clean_fp_strict": clean_summary["false_positive_strict"],
                "embed_mean_ms": timing_a3["embed_mean_ms"],
                "verify_mean_ms": timing_a3["verify_mean_ms"],
                "gt_content": overall_a3["gt_content"],
                "gt_pixel": overall_a3["gt_pixel"],
            },
        },
        "diffusion": diffusion_a3,
        "corpus": corpus_meta,
    }
    io_utils.write_json("results_v2/final/a3_16_32_benchmark.json", doc, overwrite=True, seed=MASTER_SEED, mode="classical")
    print("PHASE_8_FINAL_A3_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()

