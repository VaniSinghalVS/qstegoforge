"""Phase 4b Task 1: Full 7,000-case benchmark of hybrid Variants A and B
reusing the Phase 3a.1 harness, seeds, corpus, dual ground truth, and controls.
"""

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
from phase4b.adapter import embed_variant, verify_variant
from qsf2.crypto import BLOCK, N_BLOCKS, kem_keygen, sig_keygen
from qsf2.hybrid import BLOCKS_PER_SIDE, CT_BYTES, FRAMING_BITS, sites_B_credential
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

SIG_KEYGEN_SEED = MASTER_SEED + 1
BOOTSTRAP_SEED = 7100
BOOTSTRAP_RESAMPLES = 10000


def _b_ct_site_mask() -> np.ndarray:
    """Boolean (256, 256) mask of Variant B credential sites carrying ML-KEM ciphertext."""
    cred = sites_B_credential()
    mask = np.zeros((256, 256), dtype=bool)
    ct_start = FRAMING_BITS
    ct_end = FRAMING_BITS + CT_BYTES * 8
    for bit_idx in range(ct_start, ct_end):
        b = bit_idx // 100
        s_idx = bit_idx % 100
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        r, c = divmod(int(cred[b][s_idx]), BLOCK)
        mask[by * BLOCK + r, bx * BLOCK + c] = True
    return mask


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
        # Spec: Detected means authentic_strict is False
        det_k = sum(1 for r in nonempty if not r["authentic_strict"])
        fa_k = sum(1 for r in nonempty if r["authentic_strict"])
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
            miss_blk = sum(r["lsb_only_miss_count"] for r in nonempty)
            blk_total = sum(r["gt_pixel_blocks"] for r in nonempty)
            out["lsb_only_miss_blocks"] = int(miss_blk)
            out["gt_pixel_blocks_total"] = int(blk_total)
            out["lsb_only_miss_block_fraction"] = float(miss_blk / blk_total) if blk_total > 0 else 0.0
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
            out["lsb_only_miss_blocks"] = 0
            out["gt_pixel_blocks_total"] = 0
            out["lsb_only_miss_block_fraction"] = 0.0
    return out


def _bootstrap_mean_diff(diffs: np.ndarray, seed: int, n_resamples: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = diffs.size
    mean_val = float(np.mean(diffs))
    # Vectorized in chunks of 1000 to keep memory small
    means = np.empty(n_resamples, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        means[start:end] = np.mean(diffs[idx], axis=1)
    ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_diff_A_minus_B": mean_val,
        "ci_low_95": float(ci_low),
        "ci_high_95": float(ci_high),
        "bootstrap_seed": int(seed),
        "n_resamples": int(n_resamples),
    }


def _evaluate_localized_case(
    variant: str,
    wm: np.ndarray,
    atk_img: np.ndarray,
    dk: bytes,
    pk: bytes,
    ct_mask: np.ndarray,
    item: dict[str, Any],
    family: str,
    size_label: str,
    rep: int,
    atk_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    t1 = time.perf_counter()
    vr = verify_variant(variant, atk_img, dk=dk, pk=pk)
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

    # Extra-flag classification beyond GT_pixel
    extra_beyond_px = vr.tamper_map & ~gt_pixel
    n_extra_blocks = int(np.sum(extra_beyond_px))
    ct_changed = bool(variant == "B" and np.any(px_any & ct_mask))

    ef_info = {
        "class_i_key_collapse_cases": 0,
        "class_i_key_collapse_blocks": 0,
        "class_ii_cred_only_cases": 0,
        "class_iii_true_fp_cases": 0,
        "class_iii_true_fp_blocks": 0,
        "class_iii_evidence": None,
    }
    if ct_changed and n_extra_blocks > 0:
        ef_info["class_i_key_collapse_cases"] = 1
        ef_info["class_i_key_collapse_blocks"] = n_extra_blocks
    elif vr.n_flagged == 0 and (not vr.authentic_strict) and bool(np.any(gt_pixel)):
        ef_info["class_ii_cred_only_cases"] = 1
    elif n_extra_blocks > 0:
        ef_info["class_iii_true_fp_cases"] = 1
        ef_info["class_iii_true_fp_blocks"] = n_extra_blocks
        ef_info["class_iii_evidence"] = {
            "variant": variant,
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


def _build_variant_doc(
    variant: str,
    corpus: list[dict[str, Any]],
    primary_wm: list[dict[str, Any]],
    clean_summary: dict[str, Any],
    loc_records: list[dict[str, Any]],
    ef_totals: dict[str, int],
    class_iii_ev: list[dict[str, Any]],
    ctrl_groups: dict[str, list[dict[str, Any]]],
    embed_times_ms: list[float],
    verify_times_ms: list[float],
    phase3a1_lsb_miss: dict[str, Any],
) -> dict[str, Any]:
    by_family_size: dict[str, dict[str, Any]] = {}
    for family, size_label in LOCALIZED_CONDITIONS:
        sub = [r for r in loc_records if r["family"] == family and r["size"] == size_label]
        by_family_size[f"{family}_{size_label}"] = {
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

    overall = {
        "gt_content": _aggregate_gt(loc_records, "gt_content"),
        "gt_pixel": _aggregate_gt(loc_records, "gt_pixel"),
    }

    # Case-level LSB-only miss rate against GT_pixel
    gt_p_nonempty = [r for r in loc_records if not r["gt_pixel_empty"]]
    miss_cases = sum(1 for r in gt_p_nonempty if r["authentic_strict"])
    lsb_miss_case_ci = wilson_ci(miss_cases, len(gt_p_nonempty))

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

    timing = {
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

    return {
        "phase": "4b",
        "variant": variant,
        "master_seed": MASTER_SEED,
        "kem_keygen_seed": MASTER_SEED,
        "sig_keygen_seed": SIG_KEYGEN_SEED,
        "n_localized_cases": len(loc_records),
        "n_clean_verifications": clean_summary["n_verifications"],
        "n_control_cases": sum(len(v) for v in ctrl_groups.values()),
        "qiskit_imported": "qiskit" in sys.modules or "qiskit_aer" in sys.modules,
        "timing": timing,
        "clean_verification": clean_summary,
        "localized_aggregates": {
            "by_family_size": by_family_size,
            "by_family": by_family,
            "by_domain": by_domain,
            "overall": overall,
        },
        "lsb_only_miss_case_rate": {
            "variant": variant,
            "missed_cases": miss_cases,
            "total_gt_pixel_nonempty_cases": len(gt_p_nonempty),
            "wilson_95": lsb_miss_case_ci,
            "phase3a1_gt_pixel_false_accept_rate": phase3a1_lsb_miss,
        },
        "extra_flags_beyond_gt_pixel": {
            "totals": ef_totals,
            "class_iii_evidence": class_iii_ev,
        },
        "controls": controls_summary,
        "corpus": corpus_meta,
    }


def main() -> None:
    verify_locked.verify_locked()

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50

    p3a1 = json.loads((REPO_ROOT / "results_v2" / "phase3a_1" / "benchmark.json").read_text(encoding="utf-8"))
    p3a1_overall_c = p3a1["localized_aggregates"]["overall"]["gt_content"]
    p3a1_overall_p = p3a1["localized_aggregates"]["overall"]["gt_pixel"]
    p3a1_clean = p3a1["clean_verification"]
    p3a1_timing = p3a1["timing"]
    p3a1_lsb_miss = p3a1_overall_p["false_accept_rate"]

    corpus: list[dict[str, Any]] = []
    for idx, e in enumerate(entries):
        img_path = REPO_ROOT / e["rel_path"]
        img_arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
        corpus.append(
            {
                "index": idx,
                "dataset": e["dataset"],
                "filename": e["filename"],
                "rel_path": e["rel_path"],
                "file_sha256": _sha256_bytes(img_path.read_bytes()),
                "pixel_sha256": _sha256_bytes(img_arr.tobytes()),
                "img": img_arr,
            }
        )

    ek, dk = kem_keygen(seed=MASTER_SEED)
    pk, sk = sig_keygen(seed=SIG_KEYGEN_SEED)
    ct_mask = _b_ct_site_mask()

    embed_ms = {"A": [], "B": []}
    verify_ms = {"A": [], "B": []}
    clean_fp_global = {"A": 0, "B": 0}
    clean_fp_strict = {"A": 0, "B": 0}
    clean_flagged_total = {"A": 0, "B": 0}
    primary_wm: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}

    print("Starting clean verifications (1000 per variant)...", flush=True)
    for i, item in enumerate(corpus):
        img = item["img"]
        for k in range(N_CLEAN_SEEDS_PER_IMAGE):
            seed_ik = MASTER_SEED + k * 100 + i
            for v in ("A", "B"):
                t0 = time.perf_counter()
                er = embed_variant(v, img, ek=ek, sk=sk, seed=seed_ik)
                embed_ms[v].append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                vr = verify_variant(v, er.watermarked, dk=dk, pk=pk)
                verify_ms[v].append((time.perf_counter() - t1) * 1000.0)

                if not vr.authentic_global:
                    clean_fp_global[v] += 1
                if not vr.authentic_strict:
                    clean_fp_strict[v] += 1
                clean_flagged_total[v] += vr.n_flagged

                if k == 0:
                    primary_wm[v].append(
                        {
                            "seed": seed_ik,
                            "watermarked": er.watermarked,
                            "wm_pixel_sha256": _sha256_bytes(er.watermarked.tobytes()),
                        }
                    )

    clean_summaries = {
        v: {
            "n_images": len(corpus),
            "n_seeds_per_image": N_CLEAN_SEEDS_PER_IMAGE,
            "n_verifications": len(corpus) * N_CLEAN_SEEDS_PER_IMAGE,
            "false_positive_global": wilson_ci(clean_fp_global[v], len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
            "false_positive_strict": wilson_ci(clean_fp_strict[v], len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
            "total_flagged_blocks": clean_flagged_total[v],
        }
        for v in ("A", "B")
    }
    print(f"Clean verifications done: A_fp={clean_fp_strict['A']}/1000, B_fp={clean_fp_strict['B']}/1000", flush=True)

    loc_records: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    ef_totals: dict[str, dict[str, int]] = {
        v: {
            "class_i_key_collapse_cases": 0,
            "class_i_key_collapse_blocks": 0,
            "class_ii_cred_only_cases": 0,
            "class_iii_true_fp_cases": 0,
            "class_iii_true_fp_blocks": 0,
        }
        for v in ("A", "B")
    }
    class_iii_ev: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}

    # Temp progress file outside repo
    tmp_progress = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\f327c206-1c16-494c-bdba-9c99563222fb\scratch\phase4b_progress.json")
    tmp_progress.parent.mkdir(parents=True, exist_ok=True)

    case_counter = 0
    t_loc_start = time.perf_counter()
    for i, item in enumerate(corpus):
        wm_a = primary_wm["A"][i]["watermarked"]
        wm_b = primary_wm["B"][i]["watermarked"]

        for family, size_label in LOCALIZED_CONDITIONS:
            for rep in range(N_ATTACK_REPEATS):
                atk_seed = _derived_seed(MASTER_SEED, i, family, size_label, rep)
                donor_idx = (i + 1 + rep) % len(corpus)
                donor_item = corpus[donor_idx]

                # Generate exact Phase 3a.1 attack on each variant's watermarked image with identical RNG sequence
                atk_a, _ = _run_localized_attack(
                    wm_a, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )
                atk_b, _ = _run_localized_attack(
                    wm_b, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )

                rec_a, ef_a, ms_a = _evaluate_localized_case(
                    "A", wm_a, atk_a, dk, pk, ct_mask, item, family, size_label, rep, atk_seed
                )
                rec_b, ef_b, ms_b = _evaluate_localized_case(
                    "B", wm_b, atk_b, dk, pk, ct_mask, item, family, size_label, rep, atk_seed
                )

                verify_ms["A"].append(ms_a)
                verify_ms["B"].append(ms_b)
                loc_records["A"].append(rec_a)
                loc_records["B"].append(rec_b)

                for v, ef in (("A", ef_a), ("B", ef_b)):
                    for k_ef in ef_totals[v]:
                        ef_totals[v][k_ef] += int(ef[k_ef])
                    if ef["class_iii_evidence"] is not None:
                        class_iii_ev[v].append(ef["class_iii_evidence"])

                case_counter += 1
                if case_counter % 500 == 0 or case_counter == 7000:
                    elapsed = time.perf_counter() - t_loc_start
                    rate = case_counter / elapsed
                    eta = (7000 - case_counter) / rate if rate > 0 else 0.0
                    print(f"[{case_counter}/7000] elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
                    tmp_progress.write_text(
                        json.dumps({"completed_cases": case_counter, "elapsed_s": elapsed}), encoding="utf-8"
                    )

    # Controls: 50 x 9 = 450 per variant
    ctrl_groups: dict[str, dict[str, list[dict[str, Any]]]] = {"A": defaultdict(list), "B": defaultdict(list)}
    for i, item in enumerate(corpus):
        wm_a = primary_wm["A"][i]["watermarked"]
        wm_b = primary_wm["B"][i]["watermarked"]
        for ctrl_name, ctrl_param in CONTROL_CONDITIONS:
            ctrl_seed = _derived_seed(MASTER_SEED, i, "control", ctrl_name, 0)
            for v, wm in (("A", wm_a), ("B", wm_b)):
                ctrl_img, _ = _run_control(wm, ctrl_name, ctrl_param, np.random.default_rng(ctrl_seed))
                t1 = time.perf_counter()
                vr = verify_variant(v, ctrl_img, dk=dk, pk=pk)
                verify_ms[v].append((time.perf_counter() - t1) * 1000.0)
                gt_c = block_ground_truth(pixel_ground_truth(wm, ctrl_img))
                gt_p = block_ground_truth(pixel_changed_any(wm, ctrl_img))
                ctrl_groups[v][ctrl_name].append(
                    {
                        "authentic_global": vr.authentic_global,
                        "authentic_strict": vr.authentic_strict,
                        "flagged_fraction": float(vr.n_flagged / N_BLOCKS),
                        "gt_content_empty": not bool(np.any(gt_c)),
                        "gt_pixel_empty": not bool(np.any(gt_p)),
                    }
                )

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules, "qiskit was imported!"

    doc_A = _build_variant_doc(
        "A", corpus, primary_wm["A"], clean_summaries["A"], loc_records["A"],
        ef_totals["A"], class_iii_ev["A"], ctrl_groups["A"], embed_ms["A"], verify_ms["A"], p3a1_lsb_miss
    )
    doc_B = _build_variant_doc(
        "B", corpus, primary_wm["B"], clean_summaries["B"], loc_records["B"],
        ef_totals["B"], class_iii_ev["B"], ctrl_groups["B"], embed_ms["B"], verify_ms["B"], p3a1_lsb_miss
    )

    io_utils.write_json("results_v2/phase4b/benchmark_A.json", doc_A, overwrite=True, seed=MASTER_SEED, mode="classical")
    io_utils.write_json("results_v2/phase4b/benchmark_B.json", doc_B, overwrite=True, seed=MASTER_SEED, mode="classical")

    # Paired comparison A vs B
    recs_a = loc_records["A"]
    recs_b = loc_records["B"]
    assert len(recs_a) == len(recs_b) == 7000

    det_agree_all = sum(1 for ra, rb in zip(recs_a, recs_b) if (not ra["authentic_strict"]) == (not rb["authentic_strict"]))
    idx_c = [k for k, (ra, rb) in enumerate(zip(recs_a, recs_b)) if (not ra["gt_content_empty"]) and (not rb["gt_content_empty"])]
    det_agree_c = sum(1 for k in idx_c if (not recs_a[k]["authentic_strict"]) == (not recs_b[k]["authentic_strict"]))

    f1_diff_c = np.array([recs_a[k]["gt_content_f1"] - recs_b[k]["gt_content_f1"] for k in idx_c], dtype=np.float64)
    f1_diff_p = np.array([ra["gt_pixel_f1"] - rb["gt_pixel_f1"] for ra, rb in zip(recs_a, recs_b)], dtype=np.float64)

    paired_ab = {
        "n_cases_total": 7000,
        "detection_agreement_all": wilson_ci(det_agree_all, 7000),
        "detection_agreement_gt_content_nonempty": wilson_ci(det_agree_c, len(idx_c)),
        "block_f1_diff_gt_content": _bootstrap_mean_diff(f1_diff_c, BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES),
        "block_f1_diff_gt_pixel": _bootstrap_mean_diff(f1_diff_p, BOOTSTRAP_SEED + 1, BOOTSTRAP_RESAMPLES),
    }

    def _scheme_row(name: str, overall_c: dict[str, Any], overall_p: dict[str, Any], clean_s: dict[str, Any], t_s: dict[str, Any]) -> dict[str, Any]:
        return {
            "scheme": name,
            "clean_fp_strict": clean_s["false_positive_strict"],
            "embed_mean_ms": t_s["embed_mean_ms"],
            "verify_mean_ms": t_s["verify_mean_ms"],
            "gt_content": overall_c,
            "gt_pixel": overall_p,
        }

    comparison_doc = {
        "phase": "4b",
        "paired_A_vs_B": paired_ab,
        "schemes": {
            "phase2_1_phase3a1": _scheme_row("Phase 2.1 (no site-masked canonicalization)", p3a1_overall_c, p3a1_overall_p, p3a1_clean, p3a1_timing),
            "hybrid_A": _scheme_row("Hybrid Variant A (public, ML-DSA-44)", doc_A["localized_aggregates"]["overall"]["gt_content"], doc_A["localized_aggregates"]["overall"]["gt_pixel"], doc_A["clean_verification"], doc_A["timing"]),
            "hybrid_B": _scheme_row("Hybrid Variant B (KEM+DSA)", doc_B["localized_aggregates"]["overall"]["gt_content"], doc_B["localized_aggregates"]["overall"]["gt_pixel"], doc_B["clean_verification"], doc_B["timing"]),
        },
    }
    io_utils.write_json("results_v2/phase4b/comparison.json", comparison_doc, overwrite=True, seed=MASTER_SEED, mode="classical")

    print("PHASE_4B_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()

