"""Phase 8 Task 2: Programmatically extract all report numbers with full provenance.

Hard rules:
- No hand-typed numeric constants other than 0, 1, and list indices.
- Never read tamper-detection numbers from results_v2/phase2/; only explicitly
  allowlisted PSNR, SSIM, and gate-count paths under results_v2/phase2/ may be read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked

ALLOWED_PHASE2_PATHS = frozenset(
    {
        "psnr",
        "ssim",
        "gate_counts",
    }
)


def resolve_json_path(obj: Any, json_path: str) -> Any:
    """Resolve a dot-and-bracket JSON path (e.g. 'records[0].embed_eq' or 'controls[\"lsb_noise_0.01\"].x')."""
    cur = obj
    i = 0
    n = len(json_path)
    while i < n:
        if json_path[i] == ".":
            i += 1
            continue
        if json_path[i] == "[":
            end = json_path.index("]", i)
            inner = json_path[i + 1 : end]
            if (inner.startswith("'") and inner.endswith("'")) or (inner.startswith('"') and inner.endswith('"')):
                cur = cur[inner[1:-1]]
            else:
                cur = cur[int(inner)]
            i = end + 1
        else:
            dot = json_path.find(".", i)
            brk = json_path.find("[", i)
            stops = [p for p in (dot, brk) if p != -1]
            end = min(stops) if stops else n
            cur = cur[json_path[i:end]]
            i = end
    return cur


def read_source_value(source_file: str, json_path: str, cache: dict[str, Any]) -> Any:
    """Read json_path from source_file, enforcing the Phase 2 tamper-detection guard."""
    norm = source_file.replace("\\", "/")
    if norm.startswith("results_v2/phase2/"):
        if not any(json_path == p or json_path.startswith(p + ".") for p in ALLOWED_PHASE2_PATHS):
            raise ValueError(
                f"Refused to read {norm}:{json_path} — results_v2/phase2/ is restricted to "
                f"explicit PSNR/SSIM/gate-count entries only."
            )
    if norm not in cache:
        cache[norm] = json.loads((REPO_ROOT / norm).read_text(encoding="utf-8"))
    return resolve_json_path(cache[norm], json_path)


def _add_entry(
    entries: list[dict[str, Any]],
    cache: dict[str, Any],
    *,
    section: str,
    phase: str,
    name: str,
    unit: str,
    source_file: str,
    json_path: str,
) -> None:
    val = read_source_value(source_file, json_path, cache)
    entries.append(
        {
            "section": section,
            "phase": phase,
            "name": name,
            "value": val,
            "unit": unit,
            "source_file": source_file,
            "json_path": json_path,
        }
    )


def build_report_numbers() -> list[dict[str, Any]]:
    cache: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []

    def add(section: str, phase: str, name: str, unit: str, source_file: str, json_path: str) -> None:
        _add_entry(
            entries,
            cache,
            section=section,
            phase=phase,
            name=name,
            unit=unit,
            source_file=source_file,
            json_path=json_path,
        )

    # ------------------------------------------------------------------
    # (a) Capacity and quality
    # ------------------------------------------------------------------
    f_final = "results_v2/final/a3_16_32_benchmark.json"
    add("a", "final", "A3_s16_d32_bits_used", "bits", f_final, "capacity_quality.bits_used")
    add("a", "final", "A3_s16_d32_sites_per_block", "sites", f_final, "capacity_quality.bits_per_block")
    add("a", "final", "A3_s16_d32_fraction_pixels_sites", "ratio", f_final, "capacity_quality.fraction_pixels_sites")
    for stat in ("mean", "min", "max"):
        add("a", "final", f"A3_s16_d32_psnr_{stat}", "dB", f_final, f"capacity_quality.psnr.{stat}")
        add("a", "final", f"A3_s16_d32_ssim_{stat}", "unitless", f_final, f"capacity_quality.ssim.{stat}")

    f_4c_m = "results_v2/phase4c/measure_a2.json"
    add("a", "4c", "A2_bits_used", "bits", f_4c_m, "variant_A2.bits_used")
    add("a", "4c", "A2_sites_per_block", "sites", f_4c_m, "variant_A2.bits_per_block")
    add("a", "4c", "A2_fraction_pixels_sites", "ratio", f_4c_m, "variant_A2.fraction_pixels_sites")
    for stat in ("mean", "min", "max"):
        add("a", "4c", f"A2_psnr_{stat}", "dB", f_4c_m, f"variant_A2.psnr.{stat}")
        add("a", "4c", f"A2_ssim_{stat}", "unitless", f_4c_m, f"variant_A2.ssim.{stat}")

    f_4a = "results_v2/phase4a/measure.json"
    for v_key, label in (("variant_A", "A"), ("variant_B", "B")):
        add("a", "4a", f"{label}_bits_used", "bits", f_4a, f"{v_key}.bits_used")
        add("a", "4a", f"{label}_sites_per_block", "sites", f_4a, f"{v_key}.bits_per_block")
        add("a", "4a", f"{label}_fraction_pixels_sites", "ratio", f_4a, f"{v_key}.fraction_pixels_sites")
        for stat in ("mean", "min", "max"):
            add("a", "4a", f"{label}_psnr_{stat}", "dB", f_4a, f"{v_key}.psnr.{stat}")
            add("a", "4a", f"{label}_ssim_{stat}", "unitless", f_4a, f"{v_key}.ssim.{stat}")
    add("a", "4a", "phase4a_variant_A_psnr_minus_v3_pred", "dB", f_4a, "comparison_against_phase2b_v3.variant_A_psnr_minus_v3_pred")
    add("a", "4a", "phase4a_variant_B_psnr_minus_v3_pred", "dB", f_4a, "comparison_against_phase2b_v3.variant_B_psnr_minus_v3_pred")

    f_5a_m = "results_v2/phase5a/measure.json"
    for sch in ("ml-dsa-44", "ml-dsa-65", "ml-dsa-87", "ed25519", "W1", "W2", "W3"):
        add("a", "5a", f"{sch}_total_bits", "bits", f_5a_m, f"schemes.{sch}.total_bits")
        add("a", "5a", f"{sch}_sites_per_block", "sites", f_5a_m, f"schemes.{sch}.sites_per_block")
        add("a", "5a", f"{sch}_fraction_pixels", "ratio", f_5a_m, f"schemes.{sch}.fraction_pixels_carrying_data")
        for stat in ("mean", "min", "max"):
            add("a", "5a", f"{sch}_psnr_{stat}", "dB", f_5a_m, f"schemes.{sch}.psnr.{stat}")
            add("a", "5a", f"{sch}_ssim_{stat}", "unitless", f_5a_m, f"schemes.{sch}.ssim.{stat}")
    for pk_diff in ("ml_dsa_44_minus_ed25519", "ed25519_minus_W3", "ml_dsa_65_minus_ml_dsa_44", "ml_dsa_87_minus_ml_dsa_44"):
        add("a", "5a", f"paired_psnr_{pk_diff}_mean", "dB", f_5a_m, f"paired_psnr_differences_db.{pk_diff}.mean_diff_A_minus_B")
        add("a", "5a", f"paired_psnr_{pk_diff}_ci_low", "dB", f_5a_m, f"paired_psnr_differences_db.{pk_diff}.ci_low_95")
        add("a", "5a", f"paired_psnr_{pk_diff}_ci_high", "dB", f_5a_m, f"paired_psnr_differences_db.{pk_diff}.ci_high_95")

    # ------------------------------------------------------------------
    # (b) Localization and detection tables
    # ------------------------------------------------------------------
    loc_sources = (
        ("final", "A3_s16_d32", f_final),
        ("4c", "A2", "results_v2/phase4c/benchmark_A2.json"),
        ("4b", "A", "results_v2/phase4b/benchmark_A.json"),
        ("4b", "B", "results_v2/phase4b/benchmark_B.json"),
        ("3a_1", "Phase2_1", "results_v2/phase3a_1/benchmark.json"),
    )
    for ph, label, src in loc_sources:
        add("b", ph, f"{label}_clean_fp_strict_rate", "ratio", src, "clean_verification.false_positive_strict.rate")
        add("b", ph, f"{label}_clean_fp_strict_ci_low", "ratio", src, "clean_verification.false_positive_strict.ci_low")
        add("b", ph, f"{label}_clean_fp_strict_ci_high", "ratio", src, "clean_verification.false_positive_strict.ci_high")
        for gt in ("gt_content", "gt_pixel"):
            base = f"localized_aggregates.overall.{gt}"
            add("b", ph, f"{label}_{gt}_detection_rate", "ratio", src, f"{base}.detection_rate.rate")
            add("b", ph, f"{label}_{gt}_detection_ci_low", "ratio", src, f"{base}.detection_rate.ci_low")
            add("b", ph, f"{label}_{gt}_detection_ci_high", "ratio", src, f"{base}.detection_rate.ci_high")
            add("b", ph, f"{label}_{gt}_false_accept_rate", "ratio", src, f"{base}.false_accept_rate.rate")
            add("b", ph, f"{label}_{gt}_false_accept_ci_low", "ratio", src, f"{base}.false_accept_rate.ci_low")
            add("b", ph, f"{label}_{gt}_false_accept_ci_high", "ratio", src, f"{base}.false_accept_rate.ci_high")
            add("b", ph, f"{label}_{gt}_exact_eq_rate", "ratio", src, f"{base}.exact_equality_rate.rate")
            add("b", ph, f"{label}_{gt}_exact_eq_ci_low", "ratio", src, f"{base}.exact_equality_rate.ci_low")
            add("b", ph, f"{label}_{gt}_exact_eq_ci_high", "ratio", src, f"{base}.exact_equality_rate.ci_high")
            add("b", ph, f"{label}_{gt}_mean_block_f1", "unitless", src, f"{base}.mean_block_f1")
            add("b", ph, f"{label}_{gt}_mean_block_iou", "unitless", src, f"{base}.mean_block_iou")
        add("b", ph, f"{label}_mean_pixel_iou_content", "unitless", src, "localized_aggregates.overall.gt_content.mean_pixel_iou")
        add("b", ph, f"{label}_mean_resolution_bound_iou", "unitless", src, "localized_aggregates.overall.gt_content.mean_resolution_bound_iou")

    # LSB-only miss rate beside Phase 3a.1
    for ph, label, src in (
        ("final", "A3_s16_d32", f_final),
        ("4c", "A2", "results_v2/phase4c/benchmark_A2.json"),
        ("4b", "A", "results_v2/phase4b/benchmark_A.json"),
        ("4b", "B", "results_v2/phase4b/benchmark_B.json"),
    ):
        add("b", ph, f"{label}_lsb_only_miss_cases", "count", src, "lsb_only_miss_case_rate.missed_cases")
        add("b", ph, f"{label}_lsb_only_miss_rate", "ratio", src, "lsb_only_miss_case_rate.wilson_95.rate")
        add("b", ph, f"{label}_lsb_only_miss_phase3a1_ref_rate", "ratio", src, "lsb_only_miss_case_rate.phase3a1_gt_pixel_false_accept_rate.rate")

    # Extra-flag classes
    add("b", "final", "A3_extra_flags_class_ii_cred_only", "count", f_final, "extra_flags_beyond_gt_pixel.totals.class_ii_cred_only_cases")
    add("b", "final", "A3_extra_flags_class_iii_true_fp", "count", f_final, "extra_flags_beyond_gt_pixel.totals.class_iii_true_fp_cases")
    add("b", "4c", "A2_extra_flags_class_ii_cred_only", "count", "results_v2/phase4c/benchmark_A2.json", "extra_flags_beyond_gt_pixel.totals.class_ii_cred_only_cases")
    add("b", "4c", "A2_extra_flags_class_iii_true_fp", "count", "results_v2/phase4c/benchmark_A2.json", "extra_flags_beyond_gt_pixel.totals.class_iii_true_fp_cases")
    add("b", "4b", "A_extra_flags_class_iii_true_fp", "count", "results_v2/phase4b/benchmark_A.json", "extra_flags_beyond_gt_pixel.totals.class_iii_true_fp_cases")
    add("b", "4b", "B_extra_flags_class_i_key_collapse", "count", "results_v2/phase4b/benchmark_B.json", "extra_flags_beyond_gt_pixel.totals.class_i_key_collapse_cases")
    add("b", "4b", "B_extra_flags_class_iii_true_fp", "count", "results_v2/phase4b/benchmark_B.json", "extra_flags_beyond_gt_pixel.totals.class_iii_true_fp_cases")

    # ------------------------------------------------------------------
    # (c) Controls (Final A3)
    # ------------------------------------------------------------------
    ctrl_names = (
        "jpeg_95",
        "jpeg_75",
        "gaussian_noise_1",
        "gaussian_noise_4",
        "resize_128",
        "lsb_noise_0.01",
        "lsb_noise_0.1",
        "lsb_noise_0.5",
        "lsb_strip",
    )
    for cname in ctrl_names:
        cpath = f'controls["{cname}"]' if "." in cname else f"controls.{cname}"
        add("c", "final", f"ctrl_{cname}_authentic_strict_rate", "ratio", f_final, f"{cpath}.authentic_strict_rate.rate")
        add("c", "final", f"ctrl_{cname}_mean_flagged_fraction", "ratio", f_final, f"{cpath}.mean_flagged_fraction")

    # ------------------------------------------------------------------
    # (d) Sweep (Phase 5b) and A3 spot-checks (Phase 5c)
    # ------------------------------------------------------------------
    f_5b = "results_v2/phase5b/sweep.json"
    sweep_data = json.loads((REPO_ROOT / f_5b).read_text(encoding="utf-8"))
    for cfg_key in sweep_data["configs"]:
        add("d", "5b", f"sweep_{cfg_key}_sites_per_block", "sites", f_5b, f"configs.{cfg_key}.capacity.sites_per_block")
        add("d", "5b", f"sweep_{cfg_key}_psnr_mean", "dB", f_5b, f"configs.{cfg_key}.capacity.psnr.mean")
        add("d", "5b", f"sweep_{cfg_key}_loc_detection_rate", "ratio", f_5b, f"configs.{cfg_key}.localization.detection_rate.rate")
        add("d", "5b", f"sweep_{cfg_key}_loc_pixel_iou", "unitless", f_5b, f"configs.{cfg_key}.localization.mean_pixel_iou")
        add("d", "5b", f"sweep_{cfg_key}_loc_res_bound_iou", "unitless", f_5b, f"configs.{cfg_key}.localization.mean_resolution_bound_iou")
        add("d", "5b", f"sweep_{cfg_key}_diff_pixel_iou", "unitless", f_5b, f"configs.{cfg_key}.diffusion_composited.mean_pixel_iou")

    for dkey in ("d8", "d16", "d24", "d32"):
        add("d", "5b", f"sweep_collision_{dkey}_count", "count", f_5b, f"hash_collisions.{dkey}.collisions")
        add("d", "5b", f"sweep_collision_{dkey}_rate", "ratio", f_5b, f"hash_collisions.{dkey}.wilson_95.rate")
    for ekey in ("s16_d8", "s16_d16"):
        add("d", "5b", f"sweep_e2e_misses_{ekey}_count", "count", f_5b, f"end_to_end_misses.{ekey}.misses")
        add("d", "5b", f"sweep_e2e_misses_{ekey}_rate", "ratio", f_5b, f"end_to_end_misses.{ekey}.wilson_95.rate")

    f_5c_b = "results_v2/phase5c/a3_benchmark.json"
    for cfg_key in ("s16_d32", "s8_d8", "s8_d16"):
        add("d", "5c", f"p5c_a3_{cfg_key}_loc_detection_rate", "ratio", f_5c_b, f"configs.{cfg_key}.a3_localization.detection_rate.rate")
        add("d", "5c", f"p5c_a3_{cfg_key}_loc_pixel_iou", "unitless", f_5c_b, f"configs.{cfg_key}.a3_localization.mean_pixel_iou")
        add("d", "5c", f"p5c_a3_{cfg_key}_diff_pixel_iou", "unitless", f_5c_b, f"configs.{cfg_key}.a3_diffusion_composited.mean_pixel_iou")

    # ------------------------------------------------------------------
    # (e) Attacks (Phase 5a) and Adaptive Forgery / Pad flips (Phase 5c)
    # ------------------------------------------------------------------
    f_5a_a = "results_v2/phase5a/attacks.json"
    atk_data = json.loads((REPO_ROOT / f_5a_a).read_text(encoding="utf-8"))
    for sch in atk_data["schemes"]:
        for atk in atk_data["attacks"]:
            add("e", "5a", f"atk_{sch}_{atk}_accept_rate", "ratio", f_5a_a, f"results.{sch}.{atk}.acceptance_rate.rate")
            add("e", "5a", f"atk_{sch}_{atk}_ci_low", "ratio", f_5a_a, f"results.{sch}.{atk}.acceptance_rate.ci_low")
            add("e", "5a", f"atk_{sch}_{atk}_ci_high", "ratio", f_5a_a, f"results.{sch}.{atk}.acceptance_rate.ci_high")

    f_5c_sum = "results_v2/phase5c/phase_summary.json"
    add("e", "5c", "pad_flip_a3_all_12_configs", "summary", f_5c_sum, "t3_pad_flip_finding.a3_all_12_configs")
    add("e", "5c", "pad_flip_verify_sweep_all_12_configs", "summary", f_5c_sum, "t3_pad_flip_finding.verify_sweep_all_12_configs")
    add("e", "5c", "pad_flip_variant_B", "summary", f_5c_sum, "t3_pad_flip_finding.verify_B_variant_B")

    f_5c_af = "results_v2/phase5c/adaptive_forgery.json"
    for cfg_key in ("s16_d8", "s16_d16", "s8_d8", "s8_d16", "s16_d24"):
        add("e", "5c", f"af_{cfg_key}_found_count", "count", f_5c_af, f"results.{cfg_key}.found_count")
        add("e", "5c", f"af_{cfg_key}_trials_mean", "trials", f_5c_af, f"results.{cfg_key}.trials_mean")
        add("e", "5c", f"af_{cfg_key}_verify_sweep_accepted", "count", f_5c_af, f"results.{cfg_key}.verify_sweep_accepted")
        add("e", "5c", f"af_{cfg_key}_verify_A3_accepted", "count", f_5c_af, f"results.{cfg_key}.verify_A3_accepted")
    add("e", "5c", "af_measured_hash_rate", "trials/s", f_5c_af, "extrapolation.measured_hash_rate_trials_per_sec")
    add("e", "5c", "af_extrap_d32_hours", "hours", f_5c_af, "extrapolation.d32_expected_hours")
    add("e", "5c", "af_extrap_d48_years", "years", f_5c_af, "extrapolation.d48_expected_years")

    # ------------------------------------------------------------------
    # (f) Diffusion (Phase 4b, 4c, Final) and Resize control
    # ------------------------------------------------------------------
    f_4b_d = "results_v2/phase4b/diffusion.json"
    for key in ("A_composited_64", "A_composited_128", "A_raw_only_64", "A_raw_only_128", "B_composited_64", "B_composited_128", "B_raw_only_64", "B_raw_only_128"):
        add("f", "4b", f"diff_{key}_detection_rate", "ratio", f_4b_d, f"aggregates_by_variant_mode_size.{key}.detection_rate.rate")
        add("f", "4b", f"diff_{key}_mean_flagged_fraction", "ratio", f_4b_d, f"aggregates_by_variant_mode_size.{key}.mean_flagged_fraction")
        if "composited" in key:
            add("f", "4b", f"diff_{key}_mean_block_f1", "unitless", f_4b_d, f"aggregates_by_variant_mode_size.{key}.mean_block_f1")

    f_4c_d = "results_v2/phase4c/diffusion_a2.json"
    for key in ("A2_composited_64", "A2_composited_128", "A2_raw_only_64", "A2_raw_only_128"):
        add("f", "4c", f"diff_{key}_detection_rate", "ratio", f_4c_d, f"aggregates_a2.{key}.detection_rate.rate")
        add("f", "4c", f"diff_{key}_mean_flagged_fraction", "ratio", f_4c_d, f"aggregates_a2.{key}.mean_flagged_fraction")
        if "composited" in key:
            add("f", "4c", f"diff_{key}_mean_block_f1", "unitless", f_4c_d, f"aggregates_a2.{key}.mean_block_f1")

    for key in ("A3_composited_64", "A3_composited_128", "A3_raw_only_64", "A3_raw_only_128"):
        add("f", "final", f"diff_{key}_detection_rate", "ratio", f_final, f"diffusion.aggregates.{key}.detection_rate.rate")
        add("f", "final", f"diff_{key}_mean_flagged_fraction", "ratio", f_final, f"diffusion.aggregates.{key}.mean_flagged_fraction")
        if "composited" in key:
            add("f", "final", f"diff_{key}_mean_block_f1", "unitless", f_final, f"diffusion.aggregates.{key}.mean_block_f1")
            add("f", "final", f"diff_{key}_exact_eq_rate", "ratio", f_final, f"diffusion.aggregates.{key}.exact_equality_rate.rate")

    f_4c_rc = "results_v2/phase4c/resize_control.json"
    add("f", "4c", "resize_roundtrip_fraction_changed_mean", "ratio", f_4c_rc, "resize_roundtrip.overall.fraction_changed_mean")
    add("f", "4c", "resize_roundtrip_mean_abs_diff_mean", "levels", f_4c_rc, "resize_roundtrip.overall.mean_abs_diff_mean")

    # ------------------------------------------------------------------
    # (g) Metadata study (Phase 6b)
    # ------------------------------------------------------------------
    f_6b = "results_v2/phase6b/strip_report.json"
    s6b = json.loads((REPO_ROOT / f_6b).read_text(encoding="utf-8"))
    for op_id, op_rec in s6b["operations"].items():
        if op_rec.get("available"):
            add("g", "6b", f"op_{op_id}_pixel_exact_count", "count", f_6b, f"operations.{op_id}.pixel_exact_count")
            add("g", "6b", f"op_{op_id}_a3_strict_rate", "ratio", f_6b, f"operations.{op_id}.a3_authentic_strict.rate")
            add("g", "6b", f"op_{op_id}_meta_chunk_survived", "count", f_6b, f"operations.{op_id}.metadata_standin_chunk_survived_count")
        else:
            add("g", "6b", f"op_{op_id}_available", "bool", f_6b, f"operations.{op_id}.available")
    add("g", "6b", "file_size_orig_default_mean", "bytes", f_6b, "file_sizes_bytes.original_default_png_mean_bytes")
    add("g", "6b", "file_size_a3_default_mean", "bytes", f_6b, "file_sizes_bytes.a3_default_png_mean_bytes")
    add("g", "6b", "file_size_a3_compress9_mean", "bytes", f_6b, "file_sizes_bytes.a3_compress9_png_mean_bytes")
    add("g", "6b", "file_size_standin_mean", "bytes", f_6b, "file_sizes_bytes.metadata_standin_png_mean_bytes")
    add("g", "6b", "in_band_cost_default_mean", "bytes", f_6b, "file_sizes_bytes.in_band_cost_default_bytes.mean_diff_A_minus_B")
    add("g", "6b", "metadata_standin_cost_mean", "bytes", f_6b, "file_sizes_bytes.metadata_standin_cost_bytes.mean_diff_A_minus_B")

    # ------------------------------------------------------------------
    # (h) Quantum (Phase 7)
    # ------------------------------------------------------------------
    f_7e = "results_v2/phase7/equivalence.json"
    add("h", "7", "quantum_equivalence_all_passed", "bool", f_7e, "all_passed")
    add("h", "7", "quantum_equivalence_n_pairs", "count", f_7e, "n_image_d_pairs")

    f_7r = "results_v2/phase7/resources.json"
    for rk in ("logical_mcx", "logical_total_gates", "logical_depth", "transpiled_opt_0_cx", "transpiled_opt_0_depth", "transpiled_opt_1_cx", "transpiled_opt_1_depth"):
        add("h", "7", f"quantum_{rk}_image_total_from_sampled", "count", f_7r, f"image_totals_256_blocks.{rk}.image_total_256_blocks_computed")
        add("h", "7", f"quantum_{rk}_note", "text", f_7r, f"image_totals_256_blocks.{rk}.image_total_note")
    add("h", "7", "quantum_statevector_bytes_per_block", "bytes", f_7r, "memory.statevector_bytes_per_block")
    add("h", "7", "quantum_embed_mean_sec", "s", f_7r, "timing_per_image_d32.quantum_embed_mean_sec")
    add("h", "7", "quantum_verify_mean_sec", "s", f_7r, "timing_per_image_d32.quantum_verify_mean_sec")

    # ------------------------------------------------------------------
    # (i) Environment, code fingerprint, qsf2 SHA-256, locked manifest SHA-256
    # ------------------------------------------------------------------
    add("i", "final", "python_version", "version", f_final, "_metadata.python_version")
    add("i", "final", "code_fingerprint", "sha256", f_final, "_metadata.code_fingerprint")
    meta_libs = json.loads((REPO_ROOT / f_final).read_text(encoding="utf-8"))["_metadata"]["library_versions"]
    for lib_name in sorted(meta_libs.keys()):
        add("i", "final", f"lib_{lib_name}", "version", f_final, f"_metadata.library_versions.{lib_name}")

    f_6b_sum = "results_v2/phase6b/phase_summary.json"
    qsf2_hashes = json.loads((REPO_ROOT / f_6b_sum).read_text(encoding="utf-8"))["immutable_qsf2_hashes"]
    for mod_path in sorted(qsf2_hashes.keys()):
        add("i", "6b", f"sha256_{mod_path}", "sha256", f_6b_sum, f'immutable_qsf2_hashes["{mod_path}"]')

    add("i", "final", "locked_manifest_sha256", "sha256", "results_v2/final/deviations_register.json", "locked_manifest_sha256")

    return entries


def main() -> None:
    verify_locked.verify_locked()
    entries = build_report_numbers()

    by_section: dict[str, int] = {}
    for e in entries:
        by_section[e["section"]] = by_section.get(e["section"], 0) + 1

    doc = {
        "phase": "8_final",
        "n_entries": len(entries),
        "counts_by_section": by_section,
        "entries": entries,
    }
    io_utils.write_json("results_v2/final/report_numbers.json", doc, overwrite=True, seed=0, mode="classical")

    lines = [
        f"QStegoForge v2 Report Numbers (n={len(entries)})",
        "=" * (len("QStegoForge v2 Report Numbers") + len("=============")),
    ]
    cur_sec = None
    for e in entries:
        if e["section"] != cur_sec:
            cur_sec = e["section"]
            lines.append("")
            lines.append(f"[Section {cur_sec}]")
        lines.append(
            f"  {e['name']}: {e['value']} ({e['unit']}) <- {e['source_file']} :: {e['json_path']}"
        )
    txt_path = REPO_ROOT / "results_v2" / "final" / "report_numbers.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REPORT_NUMBERS_DONE: n={len(entries)}, sections={by_section}", flush=True)


if __name__ == "__main__":
    main()

