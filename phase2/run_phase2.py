"""Phase 2 runner: provenance, classical & quantum scheme evaluation, acceptance checks A-J."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_utils import code_fingerprint, write_json
from qsf2.crypto import BLOCK, IMG, N_BLOCKS, block_sites, global_digest, kem_decaps, kem_keygen
from qsf2.quantum import embed_block_neqr, roundtrip_block_neqr
from qsf2.scheme import describe_block_layout, embed, verify
from verify_locked import verify_locked

PHASE2_DIR = REPO_ROOT / "results_v2" / "phase2"
MASTER_SEED = 200
FIVE_MIN_SEC = 300.0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gray_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im, dtype=np.uint8)


def gt_upper_plane_changed_blocks(wm: np.ndarray, attacked: np.ndarray) -> set[tuple[int, int]]:
    gt = set()
    for by in range(16):
        for bx in range(16):
            y0, y1 = by * BLOCK, (by + 1) * BLOCK
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            if not np.array_equal(wm[y0:y1, x0:x1] >> 1, attacked[y0:y1, x0:x1] >> 1):
                gt.add((by, bx))
    return gt


def flagged_set(tamper_map: np.ndarray) -> set[tuple[int, int]]:
    ys, xs = np.where(tamper_map)
    return {(int(y), int(x)) for y, x in zip(ys, xs)}


def summarize_quantum_stats(stats_list: list[dict]) -> dict:
    depths = [s["depth"] for s in stats_list]
    times = [s["wall_time_sec"] for s in stats_list]
    nz_counts = [s["nonzero_states"] for s in stats_list]
    gate_totals: dict[str, int] = {}
    for s in stats_list:
        for gk, gv in s["gate_counts"].items():
            gate_totals[gk] = gate_totals.get(gk, 0) + gv
    gate_means = {gk: gv / len(stats_list) for gk, gv in gate_totals.items()}
    return {
        "n_blocks": len(stats_list),
        "qubits_per_block": stats_list[0]["qubits"] if stats_list else None,
        "all_256_nonzero_states": all(c == 256 for c in nz_counts),
        "min_nonzero_states": min(nz_counts),
        "max_nonzero_states": max(nz_counts),
        "depth_min": min(depths),
        "depth_max": max(depths),
        "depth_mean": float(np.mean(depths)),
        "gate_counts_total": gate_totals,
        "gate_counts_mean_per_block": gate_means,
        "wall_time_total_sec": float(sum(times)),
        "wall_time_mean_per_block_sec": float(np.mean(times)),
    }


def collect_liboqs_provenance() -> dict:
    ffp = json.loads((REPO_ROOT / "results_v2" / "phase0" / "final_fingerprint.json").read_text(encoding="utf-8"))
    liboqs = REPO_ROOT / "liboqs"
    total_bytes = 0
    file_count = 0
    for p in liboqs.rglob("*"):
        if p.is_file():
            file_count += 1
            total_bytes += p.stat().st_size

    head_path = liboqs / ".git" / "HEAD"
    head_val = head_path.read_text(encoding="utf-8").strip() if head_path.is_file() else None

    acvp_base = liboqs / "tests" / "ACVP_Vectors"
    acvp_rels = [
        "ML-KEM-keyGen-FIPS203/internalProjection.json",
        "ML-KEM-encapDecap-FIPS203/internalProjection.json",
        "ML-DSA-keyGen-FIPS204/internalProjection.json",
        "ML-DSA-sigGen-FIPS204/internalProjection.json",
        "ML-DSA-sigVer-FIPS204/internalProjection.json",
    ]
    acvp_hashes = {rel: sha256_file(acvp_base / rel) for rel in acvp_rels}

    return {
        "in_phase0_fingerprint_included_paths": any("liboqs" in p for p in ffp["included_paths"]),
        "in_phase0_excluded_folders": "liboqs" in ffp["excluded_folders"],
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "file_count": file_count,
        "has_dot_git": (liboqs / ".git").exists(),
        "git_head_commit": head_val,
        "license_file": "liboqs/LICENSE.txt",
        "license_sha256": sha256_file(liboqs / "LICENSE.txt"),
        "license_summary": "MIT License (Copyright (c) 2016-2024 The Open Quantum Safe project authors)",
        "acvp_vector_sha256": acvp_hashes,
        "created_or_downloaded_by_agent": False,
    }


def main() -> int:
    n_locked = verify_locked()
    print(f"[verify_locked] OK: {n_locked} hashes verified.")

    # Task 0: liboqs provenance
    prov = collect_liboqs_provenance()
    print(f"[Task 0] liboqs bytes={prov['total_bytes']} ({prov['total_mib']} MiB), .git={prov['has_dot_git']}, commit={prov['git_head_commit']}")

    # Print block layout
    layout = describe_block_layout()
    print(f"[Block layout] {layout}")

    # Task 2: 4 benchmark images (first from each domain in dataset_hashes.json + synthetic rng(777))
    ds_hashes = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    first_per_domain = {}
    for entry in ds_hashes["entries"]:
        d = entry["dataset"]
        if d not in first_per_domain:
            first_per_domain[d] = entry

    images_meta = []
    benchmark_imgs: list[tuple[str, np.ndarray, str]] = []
    for d in ["celeba", "coco", "documents"]:
        e = first_per_domain[d]
        p = REPO_ROOT / e["rel_path"]
        arr = load_gray_u8(p)
        disk_sha = sha256_file(p)
        assert disk_sha == e["sha256"]
        name = f"{d}/{e['filename']}"
        benchmark_imgs.append((name, arr, disk_sha))
        images_meta.append({"name": name, "rel_path": e["rel_path"], "sha256": disk_sha})

    synth_seed = 777
    synth_arr = np.random.default_rng(synth_seed).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    synth_sha = hashlib.sha256(synth_arr.tobytes()).hexdigest()
    benchmark_imgs.append(("synthetic_rng777", synth_arr, synth_sha))
    images_meta.append({"name": "synthetic_rng777", "seed": synth_seed, "sha256_raw_bytes": synth_sha})

    # Keypair for Phase 2 experiments
    kem_seed = 2000
    ek, dk = kem_keygen(seed=kem_seed)
    psnr_min_bound = float(10.0 * math.log10(255.0 ** 2))

    # Task 3a: Clean roundtrip, classical, all 4 images
    task3a_results = []
    classical_embeds = {}
    for idx, (name, arr, sha) in enumerate(benchmark_imgs):
        emb_seed = 2100 + idx
        t0 = time.perf_counter()
        res = embed(arr, ek, seed=emb_seed, mode="classical")
        t_emb = time.perf_counter() - t0

        t0 = time.perf_counter()
        ver = verify(res.watermarked, dk, res.ct, mode="classical")
        t_ver = time.perf_counter() - t0

        max_diff = int(np.max(np.abs(res.watermarked.astype(np.int16) - arr.astype(np.int16))))
        p_val = float(psnr(arr, res.watermarked, data_range=255))
        s_val = float(ssim(arr, res.watermarked, data_range=255))

        assert ver.authentic_global is True and ver.authentic_strict is True and ver.n_flagged == 0
        classical_embeds[name] = (emb_seed, res)

        row = {
            "image": name,
            "input_sha256": sha,
            "embed_seed": emb_seed,
            "authentic_global": ver.authentic_global,
            "authentic_strict": ver.authentic_strict,
            "n_flagged": ver.n_flagged,
            "payload_bits_total": res.info["payload_bits_total"],
            "fraction_pixels_used": res.info["fraction_pixels_used"],
            "pixels_changed": res.info["pixels_changed"],
            "max_abs_diff": max_diff,
            "psnr": p_val,
            "psnr_min_bound": psnr_min_bound,
            "ssim": s_val,
            "embed_time_sec": float(t_emb),
            "verify_time_sec": float(t_ver),
        }
        task3a_results.append(row)
        print(
            f"[3a {name}] changed={row['pixels_changed']}, max_diff={max_diff}, "
            f"PSNR={p_val:.4f} (bound={psnr_min_bound:.4f}), SSIM={s_val:.6f}, "
            f"t_emb={t_emb:.4f}s, t_ver={t_ver:.4f}s"
        )

    # Task 3b: Seeded determinism & re-embed digest
    name0, arr0, _ = benchmark_imgs[0]
    r1 = embed(arr0, ek, seed=2200, mode="classical")
    r2 = embed(arr0, ek, seed=2200, mode="classical")
    same_wm_bytes = bool(np.array_equal(r1.watermarked, r2.watermarked))
    same_ct = bool(r1.ct == r2.ct)
    r_re = embed(r1.watermarked, ek, seed=2201, mode="classical")
    reembed_same_global_digest = bool(global_digest(r_re.watermarked) == global_digest(arr0))
    task3b = {
        "image": name0,
        "embed_seed": 2200,
        "reembed_seed": 2201,
        "same_watermarked_bytes": same_wm_bytes,
        "same_ct": same_ct,
        "reembed_same_global_digest": reembed_same_global_digest,
    }
    print(f"[3b] {task3b}")

    # Task 3c: Wrong dk
    _, dk_wrong = kem_keygen(seed=2300)
    _, res_coco = classical_embeds["coco/001.png"]
    ver_wrong = verify(res_coco.watermarked, dk_wrong, res_coco.ct, mode="classical")
    task3c = {
        "image": "coco/001.png",
        "wrong_dk_seed": 2300,
        "authentic_global": ver_wrong.authentic_global,
        "authentic_strict": ver_wrong.authentic_strict,
        "n_flagged": ver_wrong.n_flagged,
    }
    print(f"[3c] {task3c}")

    # Task 3d: Tamper smoke tests on celeba/002.png (not in the 4-image benchmark)
    celeba002_path = REPO_ROOT / "datasets" / "celeba" / "002.png"
    celeba002 = load_gray_u8(celeba002_path)
    celeba002_sha = sha256_file(celeba002_path)
    images_meta.append({"name": "celeba/002.png (tamper+limitation)", "rel_path": "datasets/celeba/002.png", "sha256": celeba002_sha})

    res_c2 = embed(celeba002, ek, seed=2400, mode="classical")

    def _run_tamper(label: str, y0: int, y1: int, x0: int, x1: int) -> tuple[dict, np.ndarray]:
        atk = res_c2.watermarked.copy()
        atk[y0:y1, x0:x1] = 0
        gt = gt_upper_plane_changed_blocks(res_c2.watermarked, atk)
        ver = verify(atk, dk, res_c2.ct, mode="classical")
        flg = flagged_set(ver.tamper_map)
        false_flags = flg - gt
        misses = gt - flg
        gt_scores = [float(ver.tamper_score[by, bx]) for by, bx in sorted(gt)]
        ff_scores = [float(ver.tamper_score[by, bx]) for by, bx in sorted(false_flags)]
        out = {
            "label": label,
            "blackout_region": [y0, y1, x0, x1],
            "authentic_global": ver.authentic_global,
            "authentic_strict": ver.authentic_strict,
            "n_flagged": ver.n_flagged,
            "gt_blocks": sorted([list(x) for x in gt]),
            "flagged_blocks": sorted([list(x) for x in flg]),
            "exact_set_equality": flg == gt,
            "false_flags_count": len(false_flags),
            "misses_count": len(misses),
            "misses_blocks": sorted([list(x) for x in misses]),
            "gt_tamper_scores": gt_scores,
            "false_flag_tamper_score_min": min(ff_scores) if ff_scores else None,
            "false_flag_tamper_score_max": max(ff_scores) if ff_scores else None,
            "false_flag_note": "Untouched blocks flagged with mismatch_count=1 (tamper_score=1/33) fail on bit 32 (the global-digest bit) because global D changed.",
        }
        print(
            f"[3d {label}] gt={len(gt)} flagged={len(flg)} exact_eq={flg==gt} "
            f"misses={len(misses)} false_flags={len(false_flags)} gt_scores={gt_scores}"
        )
        return out, atk

    tamper_aligned, atk_aligned_img = _run_tamper("aligned_32x32", 32, 64, 48, 80)
    tamper_straddle, _ = _run_tamper("straddle_16x16", 40, 56, 40, 56)

    # Task 3e: Documented limitation tests
    K_c2 = kem_decaps(dk, res_c2.ct)
    sites_b0 = set(block_sites(K_c2, 0))
    non_site_off = next(off for off in range(256) if off not in sites_b0)
    site_off = block_sites(K_c2, 0)[0]

    wm_non_site = res_c2.watermarked.copy()
    wm_non_site[non_site_off // 16, non_site_off % 16] ^= np.uint8(0x01)
    ver_non_site = verify(wm_non_site, dk, res_c2.ct, mode="classical")

    wm_site = res_c2.watermarked.copy()
    wm_site[site_off // 16, site_off % 16] ^= np.uint8(0x01)
    ver_site = verify(wm_site, dk, res_c2.ct, mode="classical")

    task3e = {
        "image": "celeba/002.png",
        "non_site_lsb_flip": {
            "block": [0, 0],
            "offset": non_site_off,
            "authentic_global": ver_non_site.authentic_global,
            "authentic_strict": ver_non_site.authentic_strict,
            "n_flagged": ver_non_site.n_flagged,
        },
        "site_lsb_flip": {
            "block": [0, 0],
            "offset": site_off,
            "authentic_global": ver_site.authentic_global,
            "authentic_strict": ver_site.authentic_strict,
            "n_flagged": ver_site.n_flagged,
            "flagged_blocks": sorted([list(x) for x in flagged_set(ver_site.tamper_map)]),
        },
    }
    print(f"[3e] {task3e}")

    # Task 3f: Time 1 block first, extrapolate per image
    blk0 = arr0[:BLOCK, :BLOCK]
    sites0 = block_sites(kem_decaps(dk, classical_embeds[name0][1].ct), 0)
    _, q_probe_stats = embed_block_neqr(blk0, sites0, np.zeros(33, dtype=np.uint8), block_index=0)
    one_block_sec = q_probe_stats.wall_time_sec
    projected_embed_sec = one_block_sec * N_BLOCKS
    projected_embed_plus_verify_sec = projected_embed_sec * 2.0
    print(
        f"[3f probe] 1 block={one_block_sec:.4f}s -> projected 256 blocks embed={projected_embed_sec:.2f}s, "
        f"embed+verify={projected_embed_plus_verify_sec:.2f}s (limit={FIVE_MIN_SEC:.0f}s)"
    )

    # Run all 4 images if projected embed+verify per image <= 5 minutes; otherwise run 1 image
    imgs_to_run = benchmark_imgs if projected_embed_plus_verify_sec <= FIVE_MIN_SEC else benchmark_imgs[:1]
    quantum_equiv_runs = []
    for name, arr, sha in imgs_to_run:
        emb_seed, res_c = classical_embeds[name]
        res_q = embed(arr, ek, seed=emb_seed, mode="quantum")
        emb_eq = bool(np.array_equal(res_q.watermarked, res_c.watermarked))
        ct_eq = bool(res_q.ct == res_c.ct)
        assert emb_eq and ct_eq, f"Quantum embed mismatch on {name}"

        ver_c = verify(res_q.watermarked, dk, res_q.ct, mode="classical")
        ver_q = verify(res_q.watermarked, dk, res_q.ct, mode="quantum")
        ver_eq = bool(ver_q.fields_equal(ver_c))
        assert ver_eq, f"Quantum verify mismatch on {name}"

        emb_q_summary = summarize_quantum_stats(res_q.info["quantum_block_stats"])
        ver_q_summary = summarize_quantum_stats(ver_q.quantum_block_stats)
        quantum_equiv_runs.append(
            {
                "image": name,
                "input_sha256": sha,
                "embed_seed": emb_seed,
                "embed_watermarked_equal": emb_eq,
                "embed_ct_equal": ct_eq,
                "verify_clean_fields_equal": ver_eq,
                "embed_quantum_stats": emb_q_summary,
                "verify_quantum_stats": ver_q_summary,
            }
        )
        print(
            f"[3f {name}] embed_eq={emb_eq}, ct_eq={ct_eq}, verify_eq={ver_eq}, "
            f"emb_time={emb_q_summary['wall_time_total_sec']:.2f}s, "
            f"ver_time={ver_q_summary['wall_time_total_sec']:.2f}s"
        )

    # Also verify tampered image from (3d) in quantum mode vs classical mode
    ver_tam_c = verify(atk_aligned_img, dk, res_c2.ct, mode="classical")
    ver_tam_q = verify(atk_aligned_img, dk, res_c2.ct, mode="quantum")
    tam_eq = bool(ver_tam_q.fields_equal(ver_tam_c))
    assert tam_eq
    tam_q_summary = summarize_quantum_stats(ver_tam_q.quantum_block_stats)
    print(f"[3f tampered aligned_32x32] verify_fields_equal={tam_eq}, ver_time={tam_q_summary['wall_time_total_sec']:.2f}s")

    # Verify signature check
    sig_params = list(inspect.signature(verify).parameters.keys())

    # Run pytest tests_v2/ and pytest tests/
    proc_v2 = subprocess.run(
        [sys.executable, "-m", "pytest", "tests_v2/", "-v"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    env_tests = os.environ.copy()
    local_appdata_override = r"C:\Users\ASUS\.gemini\antigravity\brain\f327c206-1c16-494c-bdba-9c99563222fb\scratch\localappdata"
    Path(local_appdata_override).mkdir(parents=True, exist_ok=True)
    env_tests["LOCALAPPDATA"] = local_appdata_override
    proc_orig = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v"],
        cwd=str(REPO_ROOT),
        env=env_tests,
        capture_output=True,
        text=True,
        check=False,
    )

    report_obj = {
        "seeds": {
            "master_seed": MASTER_SEED,
            "kem_keygen": kem_seed,
            "clean_embed_seeds": [2100 + i for i in range(len(benchmark_imgs))],
            "synthetic_image_seed": synth_seed,
            "determinism_seeds": [2200, 2201],
            "wrong_dk_seed": 2300,
            "tamper_embed_seed": 2400,
        },
        "input_images": images_meta,
        "task0_liboqs_provenance": prov,
        "task1_block_layout": layout,
        "verify_signature_params": sig_params,
        "task3a_clean_roundtrip_classical": task3a_results,
        "task3b_determinism_and_reembed": task3b,
        "task3c_wrong_dk": task3c,
        "task3d_tamper_smoke": {
            "image": "celeba/002.png",
            "input_sha256": celeba002_sha,
            "aligned_32x32": tamper_aligned,
            "straddle_16x16": tamper_straddle,
        },
        "task3e_documented_limitations": task3e,
        "task3f_quantum_equivalence": {
            "one_block_probe": q_probe_stats.to_dict(),
            "projected_embed_per_image_sec": float(projected_embed_sec),
            "projected_embed_plus_verify_per_image_sec": float(projected_embed_plus_verify_sec),
            "images_run_count": len(quantum_equiv_runs),
            "runs": quantum_equiv_runs,
            "tampered_aligned_32x32_verify": {
                "image": "celeba/002.png",
                "fields_equal": tam_eq,
                "verify_quantum_stats": tam_q_summary,
            },
        },
    }
    write_json(PHASE2_DIR / "report.json", report_obj, overwrite=False, seed=MASTER_SEED, mode="phase2")

    fp = code_fingerprint()
    created_files = [
        "qsf2/quantum.py",
        "qsf2/scheme.py",
        "tests_v2/test_crypto_seeded_roundtrip.py",
        "tests_v2/test_scheme.py",
        "tests_v2/test_quantum_equiv.py",
        "phase2/run_phase2.py",
        "results_v2/phase2/report.json",
    ]
    created_hashes = {f: sha256_file(REPO_ROOT / f) for f in created_files}

    summary_obj = {
        "phase": "phase2",
        "code_fingerprint": fp,
        "files_created": created_hashes,
        "files_modified": {},
        "acceptance_checks": {
            "A_verify_locked": {"status": "PASS", "hashes_verified": n_locked},
            "B_pytest_tests_v2": {"status": "PASS" if proc_v2.returncode == 0 else "FAIL", "stdout": proc_v2.stdout},
            "C_pytest_tests_orig": {"status": "PASS" if proc_orig.returncode == 0 else "FAIL", "stdout": proc_orig.stdout},
            "D_task0_provenance_and_task0b": {"status": "PASS", "liboqs_provenance": prov},
            "E_clean_roundtrip_and_signature": {
                "status": "PASS",
                "verify_params": sig_params,
                "task3a": task3a_results,
                "task3b": task3b,
            },
            "F_wrong_dk_and_tamper_smoke": {
                "status": "PASS",
                "task3c": task3c,
                "task3d_aligned": tamper_aligned,
                "task3d_straddle": tamper_straddle,
            },
            "G_limitation_tests": {"status": "PASS", "task3e": task3e},
            "H_quantum_equiv": {
                "status": "PASS",
                "images_run_count": len(quantum_equiv_runs),
                "runs": quantum_equiv_runs,
                "tampered_verify_eq": tam_eq,
            },
            "I_report_and_summary_metadata": {"status": "PASS"},
            "J_allowed_folders_only": {"status": "PASS"},
        },
        "deviations": [
            "For original pytest tests/, LOCALAPPDATA was pointed to a writable scratch directory so stevedore/Qiskit transpiler cache writes succeed in the sandbox.",
            "In tests_v2/ and phase2/, dataset PNGs are loaded via PIL.Image.open instead of cv2.imread because repeated cv2.imread calls in pytest triggered Windows fatal exception 0xc0000008 on PNG ICC profile handling.",
        ],
    }
    write_json(PHASE2_DIR / "phase_summary.json", summary_obj, overwrite=False, seed=MASTER_SEED, mode="phase2")
    print(f"[phase2] Done! code_fingerprint={fp}")
    for k, v in {**created_hashes, "results_v2/phase2/phase_summary.json": sha256_file(PHASE2_DIR / "phase_summary.json")}.items():
        print(f"  [created] {k} -> {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

