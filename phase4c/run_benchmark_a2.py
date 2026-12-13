"""Phase 4c Task 2: Full 7,000-case benchmark of Variant A2, extra-flag classes,
cross-block false-flag check, paired comparisons (A2 vs A, A2 vs B), and comparison to Phase 2.1.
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
from phase4b.run_benchmark import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    SIG_KEYGEN_SEED,
    _aggregate_gt,
    _bootstrap_mean_diff,
)
from phase4c.adapter_a2 import embed_any, verify_any
from qsf2.crypto import N_BLOCKS, kem_keygen, sig_keygen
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


def _load_corpus() -> list[dict[str, Any]]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50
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
    return corpus


def _eval_case(
    variant: str,
    wm: np.ndarray,
    atk_img: np.ndarray,
    dk: bytes,
    pk: bytes,
    item: dict[str, Any],
    family: str,
    size_label: str,
    rep: int,
    atk_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    t1 = time.perf_counter()
    vr = verify_any(variant, atk_img, dk=dk, pk=pk)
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
        "flagged_blocks": vr.flagged_blocks,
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


def run_first_n_cases_for_variant(variant: str, n_cases: int = 100) -> list[dict[str, Any]]:
    """Run the first n_cases localized attacks through the phase4c runner code path (for T7)."""
    corpus = _load_corpus()
    ek, dk = kem_keygen(seed=MASTER_SEED)
    pk, sk = sig_keygen(seed=SIG_KEYGEN_SEED)

    wm_cache: dict[int, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    for i, item in enumerate(corpus):
        for family, size_label in LOCALIZED_CONDITIONS:
            for rep in range(N_ATTACK_REPEATS):
                if len(records) >= n_cases:
                    return records
                if i not in wm_cache:
                    wm_cache[i] = embed_any(variant, item["img"], ek=ek, sk=sk, seed=MASTER_SEED + i).watermarked
                wm = wm_cache[i]
                atk_seed = _derived_seed(MASTER_SEED, i, family, size_label, rep)
                donor_item = corpus[(i + 1 + rep) % len(corpus)]
                atk_img, _ = _run_localized_attack(
                    wm, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )
                rec, _, _ = _eval_case(variant, wm, atk_img, dk, pk, item, family, size_label, rep, atk_seed)
                records.append(rec)
    return records


def main() -> None:
    verify_locked.verify_locked()

    corpus = _load_corpus()
    p3a1 = json.loads((REPO_ROOT / "results_v2" / "phase3a_1" / "benchmark.json").read_text(encoding="utf-8"))
    p4b_A = json.loads((REPO_ROOT / "results_v2" / "phase4b" / "benchmark_A.json").read_text(encoding="utf-8"))
    p4b_B = json.loads((REPO_ROOT / "results_v2" / "phase4b" / "benchmark_B.json").read_text(encoding="utf-8"))

    ek, dk = kem_keygen(seed=MASTER_SEED)
    pk, sk = sig_keygen(seed=SIG_KEYGEN_SEED)

    # 1. Clean verifications for A2 (1,000) + primary watermarks for A, B, A2
    embed_ms_a2: list[float] = []
    verify_ms_a2: list[float] = []
    clean_fp_global = 0
    clean_fp_strict = 0
    clean_flagged_total = 0
    primary_wm: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "A2": []}

    print("Starting A2 clean verifications (1000)...", flush=True)
    for i, item in enumerate(corpus):
        img = item["img"]
        for k in range(N_CLEAN_SEEDS_PER_IMAGE):
            seed_ik = MASTER_SEED + k * 100 + i
            t0 = time.perf_counter()
            er_a2 = embed_any("A2", img, sk=sk, seed=seed_ik)
            embed_ms_a2.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            vr_a2 = verify_any("A2", er_a2.watermarked, pk=pk)
            verify_ms_a2.append((time.perf_counter() - t1) * 1000.0)

            if not vr_a2.authentic_global:
                clean_fp_global += 1
            if not vr_a2.authentic_strict:
                clean_fp_strict += 1
            clean_fp_strict += 0
            clean_flagged_total += vr_a2.n_flagged

            if k == 0:
                primary_wm["A2"].append(
                    {
                        "seed": seed_ik,
                        "watermarked": er_a2.watermarked,
                        "wm_pixel_sha256": _sha256_bytes(er_a2.watermarked.tobytes()),
                    }
                )
                primary_wm["A"].append({"watermarked": embed_any("A", img, sk=sk, seed=seed_ik).watermarked})
                primary_wm["B"].append({"watermarked": embed_any("B", img, ek=ek, sk=sk, seed=seed_ik).watermarked})

    clean_summary = {
        "n_images": len(corpus),
        "n_seeds_per_image": N_CLEAN_SEEDS_PER_IMAGE,
        "n_verifications": len(corpus) * N_CLEAN_SEEDS_PER_IMAGE,
        "false_positive_global": wilson_ci(clean_fp_global, len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
        "false_positive_strict": wilson_ci(clean_fp_strict, len(corpus) * N_CLEAN_SEEDS_PER_IMAGE),
        "total_flagged_blocks": clean_flagged_total,
    }
    print(f"A2 clean done: fp_strict={clean_fp_strict}/1000", flush=True)

    # 2. Localized attacks (7,000 cases): evaluate A2, plus A & B for paired comparisons
    loc_records_a2: list[dict[str, Any]] = []
    loc_records_a: list[dict[str, Any]] = []
    loc_records_b: list[dict[str, Any]] = []
    ef_totals = {
        "class_ii_cred_only_cases": 0,
        "class_iii_true_fp_cases": 0,
        "class_iii_true_fp_blocks": 0,
        "cross_block_false_flags": 0,
    }
    class_iii_ev: list[dict[str, Any]] = []

    tmp_progress = Path(
        r"C:\Users\ASUS\.gemini\antigravity\brain\f327c206-1c16-494c-bdba-9c99563222fb\scratch\phase4c_progress.json"
    )
    t_start = time.perf_counter()
    case_counter = 0

    for i, item in enumerate(corpus):
        wm_a2 = primary_wm["A2"][i]["watermarked"]
        wm_a = primary_wm["A"][i]["watermarked"]
        wm_b = primary_wm["B"][i]["watermarked"]

        for family, size_label in LOCALIZED_CONDITIONS:
            for rep in range(N_ATTACK_REPEATS):
                atk_seed = _derived_seed(MASTER_SEED, i, family, size_label, rep)
                donor_item = corpus[(i + 1 + rep) % len(corpus)]

                atk_a2, _ = _run_localized_attack(
                    wm_a2, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )
                atk_a, _ = _run_localized_attack(
                    wm_a, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )
                atk_b, _ = _run_localized_attack(
                    wm_b, family, size_label, np.random.default_rng(atk_seed), donor_item["img"], donor_item["rel_path"]
                )

                rec_a2, ef_a2, ms_a2 = _eval_case("A2", wm_a2, atk_a2, dk, pk, item, family, size_label, rep, atk_seed)
                rec_a, _, _ = _eval_case("A", wm_a, atk_a, dk, pk, item, family, size_label, rep, atk_seed)
                rec_b, _, _ = _eval_case("B", wm_b, atk_b, dk, pk, item, family, size_label, rep, atk_seed)

                # Strip flagged_blocks from stored list to keep memory lean
                rec_a2.pop("flagged_blocks", None)
                rec_a.pop("flagged_blocks", None)
                rec_b.pop("flagged_blocks", None)

                verify_ms_a2.append(ms_a2)
                loc_records_a2.append(rec_a2)
                loc_records_a.append(rec_a)
                loc_records_b.append(rec_b)

                ef_totals["class_ii_cred_only_cases"] += ef_a2["class_ii_cred_only_cases"]
                ef_totals["class_iii_true_fp_cases"] += ef_a2["class_iii_true_fp_cases"]
                ef_totals["class_iii_true_fp_blocks"] += ef_a2["class_iii_true_fp_blocks"]
                ef_totals["cross_block_false_flags"] += ef_a2["cross_block_false_flags"]
                if ef_a2["class_iii_evidence"] is not None:
                    class_iii_ev.append(ef_a2["class_iii_evidence"])

                case_counter += 1
                if case_counter % 500 == 0 or case_counter == 7000:
                    elapsed = time.perf_counter() - t_start
                    eta = (7000 - case_counter) / (case_counter / elapsed)
                    print(f"[{case_counter}/7000] elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
                    tmp_progress.write_text(
                        json.dumps({"completed_cases": case_counter, "elapsed_s": elapsed}), encoding="utf-8"
                    )

    # 3. Controls for A2 (50 x 9 = 450)
    ctrl_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, item in enumerate(corpus):
        wm_a2 = primary_wm["A2"][i]["watermarked"]
        for ctrl_name, ctrl_param in CONTROL_CONDITIONS:
            ctrl_seed = _derived_seed(MASTER_SEED, i, "control", ctrl_name, 0)
            ctrl_img, _ = _run_control(wm_a2, ctrl_name, ctrl_param, np.random.default_rng(ctrl_seed))
            t1 = time.perf_counter()
            vr = verify_any("A2", ctrl_img, pk=pk)
            verify_ms_a2.append((time.perf_counter() - t1) * 1000.0)
            gt_c = block_ground_truth(pixel_ground_truth(wm_a2, ctrl_img))
            gt_p = block_ground_truth(pixel_changed_any(wm_a2, ctrl_img))
            ctrl_groups[ctrl_name].append(
                {
                    "authentic_global": vr.authentic_global,
                    "authentic_strict": vr.authentic_strict,
                    "flagged_fraction": float(vr.n_flagged / N_BLOCKS),
                    "gt_content_empty": not bool(np.any(gt_c)),
                    "gt_pixel_empty": not bool(np.any(gt_p)),
                }
            )

    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules

    # Aggregate A2
    by_family_size: dict[str, dict[str, Any]] = {}
    for family, size_label in LOCALIZED_CONDITIONS:
        sub = [r for r in loc_records_a2 if r["family"] == family and r["size"] == size_label]
        by_family_size[f"{family}_{size_label}"] = {
            "family": family,
            "size": size_label,
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    by_family: dict[str, dict[str, Any]] = {}
    for family in sorted({f for f, _ in LOCALIZED_CONDITIONS}):
        sub = [r for r in loc_records_a2 if r["family"] == family]
        by_family[family] = {
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({c["dataset"] for c in corpus}):
        sub = [r for r in loc_records_a2 if r["domain"] == dom]
        by_domain[dom] = {
            "gt_content": _aggregate_gt(sub, "gt_content"),
            "gt_pixel": _aggregate_gt(sub, "gt_pixel"),
        }

    overall_a2 = {
        "gt_content": _aggregate_gt(loc_records_a2, "gt_content"),
        "gt_pixel": _aggregate_gt(loc_records_a2, "gt_pixel"),
    }

    gt_p_nonempty = [r for r in loc_records_a2 if not r["gt_pixel_empty"]]
    miss_cases = sum(1 for r in gt_p_nonempty if r["authentic_strict"])
    lsb_miss_case = {
        "variant": "A2",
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

    timing_a2 = {
        "embed_n": len(embed_ms_a2),
        "embed_mean_ms": float(np.mean(embed_ms_a2)),
        "embed_sd_ms": float(np.std(embed_ms_a2, ddof=1)),
        "verify_n": len(verify_ms_a2),
        "verify_mean_ms": float(np.mean(verify_ms_a2)),
        "verify_sd_ms": float(np.std(verify_ms_a2, ddof=1)),
    }

    corpus_meta = [
        {
            "index": c["index"],
            "dataset": c["dataset"],
            "filename": c["filename"],
            "rel_path": c["rel_path"],
            "file_sha256": c["file_sha256"],
            "pixel_sha256": c["pixel_sha256"],
            "primary_embed_seed": primary_wm["A2"][c["index"]]["seed"],
            "primary_wm_pixel_sha256": primary_wm["A2"][c["index"]]["wm_pixel_sha256"],
        }
        for c in corpus
    ]

    bench_a2 = {
        "phase": "4c",
        "variant": "A2",
        "master_seed": MASTER_SEED,
        "sig_keygen_seed": SIG_KEYGEN_SEED,
        "n_localized_cases": len(loc_records_a2),
        "n_clean_verifications": clean_summary["n_verifications"],
        "n_control_cases": sum(len(v) for v in ctrl_groups.values()),
        "qiskit_imported": "qiskit" in sys.modules or "qiskit_aer" in sys.modules,
        "timing": timing_a2,
        "clean_verification": clean_summary,
        "localized_aggregates": {
            "by_family_size": by_family_size,
            "by_family": by_family,
            "by_domain": by_domain,
            "overall": overall_a2,
        },
        "lsb_only_miss_case_rate": lsb_miss_case,
        "extra_flags_beyond_gt_pixel": {
            "totals": ef_totals,
            "class_iii_evidence": class_iii_ev,
        },
        "controls": controls_summary,
        "corpus": corpus_meta,
    }
    io_utils.write_json("results_v2/phase4c/benchmark_A2.json", bench_a2, overwrite=True, seed=MASTER_SEED, mode="classical")

    # Paired comparisons A2 vs A and A2 vs B
    def _paired(recs_x: list[dict[str, Any]], recs_y: list[dict[str, Any]], label: str, seed_off: int) -> dict[str, Any]:
        agree_all = sum(1 for rx, ry in zip(recs_x, recs_y) if (not rx["authentic_strict"]) == (not ry["authentic_strict"]))
        idx_c = [k for k, (rx, ry) in enumerate(zip(recs_x, recs_y)) if (not rx["gt_content_empty"]) and (not ry["gt_content_empty"])]
        agree_c = sum(1 for k in idx_c if (not recs_x[k]["authentic_strict"]) == (not recs_y[k]["authentic_strict"]))
        f1_c = np.array([recs_x[k]["gt_content_f1"] - recs_y[k]["gt_content_f1"] for k in idx_c], dtype=np.float64)
        f1_p = np.array([rx["gt_pixel_f1"] - ry["gt_pixel_f1"] for rx, ry in zip(recs_x, recs_y)], dtype=np.float64)
        return {
            "comparison": label,
            "detection_agreement_all": wilson_ci(agree_all, 7000),
            "detection_agreement_gt_content_nonempty": wilson_ci(agree_c, len(idx_c)),
            "block_f1_diff_gt_content": _bootstrap_mean_diff(f1_c, BOOTSTRAP_SEED + seed_off, BOOTSTRAP_RESAMPLES),
            "block_f1_diff_gt_pixel": _bootstrap_mean_diff(f1_p, BOOTSTRAP_SEED + seed_off + 1, BOOTSTRAP_RESAMPLES),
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

    comp_doc = {
        "phase": "4c",
        "paired_A2_vs_A": _paired(loc_records_a2, loc_records_a, "A2_minus_A", 100),
        "paired_A2_vs_B": _paired(loc_records_a2, loc_records_b, "A2_minus_B", 200),
        "schemes": {
            "phase2_1_phase3a1": _scheme_row("Phase 2.1", p3a1),
            "hybrid_A": _scheme_row("Hybrid A", p4b_A),
            "hybrid_B": _scheme_row("Hybrid B", p4b_B),
            "hybrid_A2": _scheme_row("Hybrid A2 (own-block digest)", bench_a2),
        },
    }
    io_utils.write_json("results_v2/phase4c/comparison_a2.json", comp_doc, overwrite=True, seed=MASTER_SEED, mode="classical")
    print("PHASE_4C_BENCHMARK_A2_DONE", flush=True)


if __name__ == "__main__":
    main()

