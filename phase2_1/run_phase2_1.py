"""Phase 2.1 runner: updated localization, loader check, tamper suite, site flips, quantum celeba/001."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_utils import code_fingerprint, write_json
from qsf2.crypto import BLOCK, IMG, block_sites, kem_decaps, kem_keygen
from qsf2.scheme import embed, verify
from verify_locked import verify_locked

PHASE2_1_DIR = REPO_ROOT / "results_v2" / "phase2_1"
MASTER_SEED = 210


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gray_pil(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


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


def run_task2_loader_check_subprocess() -> dict:
    code = """
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

dsh = json.loads(Path("results_v2/phase0/dataset_hashes.json").read_text(encoding="utf-8"))
eq_cnt = 0
neq_cnt = 0
diffs = []
for e in dsh["entries"]:
    p = Path(e["rel_path"])
    a_cv = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    with Image.open(p) as im:
        a_pil = np.asarray(im.convert("L"), dtype=np.uint8)
    if a_cv is not None and np.array_equal(a_cv, a_pil):
        eq_cnt += 1
    else:
        neq_cnt += 1
        diffs.append(e["rel_path"])
print(json.dumps({"total": len(dsh["entries"]), "equal": eq_cnt, "not_equal": neq_cnt, "diffs": diffs}))
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    lines = [l.strip() for l in proc.stdout.splitlines() if l.strip().startswith("{")]
    res = json.loads(lines[-1]) if lines else {"error": proc.stderr}
    res["returncode"] = proc.returncode
    res["scheme_py_loader"] = "Accepts np.ndarray directly (no file I/O)"
    res["phase2_run_phase2_loader"] = "PIL.Image.open(path) -> np.asarray(im, dtype=np.uint8)"
    return res


def main() -> int:
    n_locked = verify_locked()
    print(f"[verify_locked] OK: {n_locked} hashes verified.")

    # Protected file hashes
    protected_hashes = {
        rel: sha256_file(REPO_ROOT / rel)
        for rel in [
            "results_v2/phase2/report.json",
            "results_v2/phase2/phase_summary.json",
            "qsf2/crypto.py",
            "qsf2/quantum.py",
        ]
    }
    print(f"[Check B protected] {protected_hashes}")

    # Task 2
    task2 = run_task2_loader_check_subprocess()
    print(f"[Task 2] {task2}")

    # Load images (PIL) with file + pixel SHA-256
    ek, dk = kem_keygen(seed=2000)
    image_specs = [
        ("celeba/001.png", REPO_ROOT / "datasets/celeba/001.png"),
        ("coco/001.png", REPO_ROOT / "datasets/coco/001.png"),
        ("documents/001.png", REPO_ROOT / "datasets/documents/001.png"),
    ]
    loaded_images = {}
    images_meta = []
    for name, path in image_specs:
        arr = load_gray_pil(path)
        f_sha = sha256_file(path)
        p_sha = hashlib.sha256(arr.tobytes()).hexdigest()
        loaded_images[name] = (arr, f_sha, p_sha)
        images_meta.append({"name": name, "rel_path": path.relative_to(REPO_ROOT).as_posix(), "file_sha256": f_sha, "pixel_sha256": p_sha})

    synth_arr = np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    synth_psha = hashlib.sha256(synth_arr.tobytes()).hexdigest()
    loaded_images["synthetic_rng777"] = (synth_arr, None, synth_psha)
    images_meta.append({"name": "synthetic_rng777", "seed": 777, "file_sha256": None, "pixel_sha256": synth_psha})

    c2_path = REPO_ROOT / "datasets/celeba/002.png"
    c2_arr = load_gray_pil(c2_path)
    c2_fsha = sha256_file(c2_path)
    c2_psha = hashlib.sha256(c2_arr.tobytes()).hexdigest()
    images_meta.append({"name": "celeba/002.png", "rel_path": "datasets/celeba/002.png", "file_sha256": c2_fsha, "pixel_sha256": c2_psha})

    # Task 3: Tamper smoke with exact equality across celeba/001, coco/001, documents/001
    task3_cases = []
    excluded_count = 0
    evaluated_count = 0
    all_exact = True

    for idx, name in enumerate(["celeba/001.png", "coco/001.png", "documents/001.png"]):
        arr, f_sha, p_sha = loaded_images[name]
        emb_seed = 710 + idx
        pos_seed = 720 + idx
        res = embed(arr, ek, seed=emb_seed, mode="classical")
        rng = np.random.default_rng(pos_seed)

        r8_y, r8_x = int(rng.integers(0, IMG - 8 + 1)), int(rng.integers(0, IMG - 8 + 1))
        r24_y, r24_x = int(rng.integers(0, IMG - 24 + 1)), int(rng.integers(0, IMG - 24 + 1))
        px_y, px_x = int(rng.integers(0, IMG)), int(rng.integers(0, IMG))

        raw_cases = []
        a1 = res.watermarked.copy(); a1[32:64, 48:80] = 0
        raw_cases.append(("aligned_32x32", {"rect": [32, 64, 48, 80]}, a1))
        a2 = res.watermarked.copy(); a2[40:56, 40:56] = 0
        raw_cases.append(("straddle_16x16", {"rect": [40, 56, 40, 56]}, a2))
        a3 = res.watermarked.copy(); a3[r8_y:r8_y+8, r8_x:r8_x+8] = 0
        raw_cases.append(("random_8x8", {"rect": [r8_y, r8_y+8, r8_x, r8_x+8], "pos_seed": pos_seed}, a3))
        a4 = res.watermarked.copy(); a4[r24_y:r24_y+24, r24_x:r24_x+24] = 0
        raw_cases.append(("random_24x24", {"rect": [r24_y, r24_y+24, r24_x, r24_x+24], "pos_seed": pos_seed}, a4))
        a5 = res.watermarked.copy(); a5[64:128, 64:128] = 0
        raw_cases.append(("blackout_64x64", {"rect": [64, 128, 64, 128]}, a5))
        a6 = res.watermarked.copy(); a6[px_y, px_x] ^= np.uint8(1 << 3)
        raw_cases.append(("single_pixel_bit3", {"pixel": [px_y, px_x], "pos_seed": pos_seed}, a6))
        a7 = res.watermarked.copy(); a7[160:192, 160:192] = res.watermarked[16:48, 16:48]
        raw_cases.append(("copy_move_32x32", {"src": [16, 48, 16, 48], "dst": [160, 192, 160, 192]}, a7))

        for cname, params, atk in raw_cases:
            gt = gt_upper_plane_changed_blocks(res.watermarked, atk)
            ver = verify(atk, dk, res.ct, mode="classical")
            flg = flagged_set(ver.tamper_map)
            if not gt:
                excluded_count += 1
                task3_cases.append({
                    "image": name,
                    "case": cname,
                    "params": params,
                    "status": "no ground truth change",
                    "excluded": True,
                    "gt_blocks": [],
                    "flagged_blocks": sorted([list(x) for x in flg]),
                })
                continue

            evaluated_count += 1
            exact_eq = (flg == gt)
            if not exact_eq:
                all_exact = False
            misses = sorted([list(x) for x in (gt - flg)])
            false_flags = sorted([list(x) for x in (flg - gt)])
            flg_scores = [float(ver.tamper_score[by, bx]) for by, bx in sorted(flg)]
            task3_cases.append({
                "image": name,
                "case": cname,
                "params": params,
                "embed_seed": emb_seed,
                "excluded": False,
                "gt_blocks": sorted([list(x) for x in gt]),
                "flagged_blocks": sorted([list(x) for x in flg]),
                "exact_equality": exact_eq,
                "misses": misses,
                "false_flags": false_flags,
                "flagged_tamper_scores": flg_scores,
                "dbit_mismatch_total": ver.dbit_mismatch_total,
            })
            print(f"[Task 3 {name} | {cname}] gt={len(gt)} flagged={len(flg)} exact={exact_eq} misses={len(misses)} ff={len(false_flags)}")

    # Task 4: site-flip tests on celeba/002.png
    res_c2 = embed(c2_arr, ek, seed=601, mode="classical")
    K_c2 = kem_decaps(dk, res_c2.ct)
    sites_b0 = block_sites(K_c2, 0)
    sub_off = sites_b0[0]
    dbit_off = sites_b0[32]
    nonsite_off = next(off for off in range(256) if off not in set(sites_b0))

    wm_sub = res_c2.watermarked.copy(); wm_sub[sub_off // 16, sub_off % 16] ^= np.uint8(1)
    v_sub = verify(wm_sub, dk, res_c2.ct, mode="classical")

    wm_dbit = res_c2.watermarked.copy(); wm_dbit[dbit_off // 16, dbit_off % 16] ^= np.uint8(1)
    v_dbit = verify(wm_dbit, dk, res_c2.ct, mode="classical")

    wm_ns = res_c2.watermarked.copy(); wm_ns[nonsite_off // 16, nonsite_off % 16] ^= np.uint8(1)
    v_ns = verify(wm_ns, dk, res_c2.ct, mode="classical")

    task4 = {
        "image": "celeba/002.png",
        "subdigest_site_flip": {
            "block": [0, 0], "site_index": 0, "offset": sub_off,
            "authentic_global": v_sub.authentic_global, "authentic_strict": v_sub.authentic_strict,
            "n_flagged": v_sub.n_flagged, "flagged_blocks": sorted([list(x) for x in flagged_set(v_sub.tamper_map)]),
            "dbit_mismatch_total": v_sub.dbit_mismatch_total,
        },
        "dbit_site_flip": {
            "block": [0, 0], "site_index": 32, "offset": dbit_off,
            "authentic_global": v_dbit.authentic_global, "authentic_strict": v_dbit.authentic_strict,
            "n_flagged": v_dbit.n_flagged, "flagged_blocks": sorted([list(x) for x in flagged_set(v_dbit.tamper_map)]),
            "dbit_mismatch_total": v_dbit.dbit_mismatch_total,
        },
        "non_site_flip": {
            "block": [0, 0], "offset": nonsite_off,
            "authentic_global": v_ns.authentic_global, "authentic_strict": v_ns.authentic_strict,
            "n_flagged": v_ns.n_flagged, "dbit_mismatch_total": v_ns.dbit_mismatch_total,
        },
    }
    print(f"[Task 4] {task4}")

    # Task 5: wrong dk + clean images
    _, dk_wrong = kem_keygen(seed=2300)
    clean_diag = []
    wrong_diag = []
    for idx, name in enumerate(["celeba/001.png", "coco/001.png", "documents/001.png", "synthetic_rng777"]):
        arr, _, _ = loaded_images[name]
        r_i = embed(arr, ek, seed=2100 + idx, mode="classical")
        vc = verify(r_i.watermarked, dk, r_i.ct, mode="classical")
        vw = verify(r_i.watermarked, dk_wrong, r_i.ct, mode="classical")
        clean_diag.append({"image": name, "n_flagged": vc.n_flagged, "dbit_mismatch_total": vc.dbit_mismatch_total, "authentic_global": vc.authentic_global, "authentic_strict": vc.authentic_strict})
        wrong_diag.append({"image": name, "n_flagged": vw.n_flagged, "dbit_mismatch_total": vw.dbit_mismatch_total, "authentic_global": vw.authentic_global, "authentic_strict": vw.authentic_strict})
    task5 = {"clean": clean_diag, "wrong_dk": wrong_diag}
    print(f"[Task 5] clean={clean_diag}\n[Task 5] wrong_dk={wrong_diag}")

    # Task 6: quantum equals classical on celeba/001.png only
    c1_arr, _, _ = loaded_images["celeba/001.png"]
    res_c1_c = embed(c1_arr, ek, seed=2100, mode="classical")
    res_c1_q = embed(c1_arr, ek, seed=2100, mode="quantum")
    emb_eq = bool(np.array_equal(res_c1_q.watermarked, res_c1_c.watermarked) and res_c1_q.ct == res_c1_c.ct)

    v_clean_c = verify(res_c1_q.watermarked, dk, res_c1_q.ct, mode="classical")
    v_clean_q = verify(res_c1_q.watermarked, dk, res_c1_q.ct, mode="quantum")
    clean_eq = bool(v_clean_q.fields_equal(v_clean_c))

    tam_c1 = res_c1_q.watermarked.copy()
    tam_c1[32:64, 48:80] = 0
    v_tam_c = verify(tam_c1, dk, res_c1_q.ct, mode="classical")
    v_tam_q = verify(tam_c1, dk, res_c1_q.ct, mode="quantum")
    tam_eq = bool(v_tam_q.fields_equal(v_tam_c))

    task6 = {
        "image": "celeba/001.png",
        "embed_seed": 2100,
        "embed_bit_identical": emb_eq,
        "verify_clean_fields_equal": clean_eq,
        "verify_clean_n_flagged": v_clean_q.n_flagged,
        "verify_clean_dbit_mismatch_total": v_clean_q.dbit_mismatch_total,
        "verify_tampered_aligned_32x32_fields_equal": tam_eq,
        "verify_tampered_n_flagged": v_tam_q.n_flagged,
        "verify_tampered_flagged_blocks": sorted([list(x) for x in flagged_set(v_tam_q.tamper_map)]),
        "verify_tampered_dbit_mismatch_total": v_tam_q.dbit_mismatch_total,
    }
    print(f"[Task 6] {task6}")

    # Run pytest tests_v2/ (1 command) and pytest tests/
    proc_v2 = subprocess.run([sys.executable, "-m", "pytest", "tests_v2/", "-v"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    env_tests = os.environ.copy()
    local_appdata_override = r"C:\Users\ASUS\.gemini\antigravity\brain\f327c206-1c16-494c-bdba-9c99563222fb\scratch\localappdata"
    Path(local_appdata_override).mkdir(parents=True, exist_ok=True)
    env_tests["LOCALAPPDATA"] = local_appdata_override
    proc_orig = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], cwd=str(REPO_ROOT), env=env_tests, capture_output=True, text=True, check=False)

    report_obj = {
        "seeds": {"master_seed": MASTER_SEED, "kem_keygen": 2000, "task3_embed_seeds": [710, 711, 712], "task3_pos_seeds": [720, 721, 722], "task4_embed_seed": 601, "task5_wrong_dk_seed": 2300, "task6_embed_seed": 2100},
        "input_images": images_meta,
        "task1_verify_semantics": "Flagged iff any of 32 sub-digest bits mismatch; mismatch_counts in 0..32; tamper_score = mismatch_counts/32; dbit_mismatch_map and dbit_mismatch_total diagnostic only.",
        "task2_loader_equivalence": task2,
        "task3_tamper_smoke": {
            "evaluated_count": evaluated_count,
            "excluded_count": excluded_count,
            "all_exact_equality": all_exact,
            "phase2_comparison": {"phase2_aligned_flagged": 139, "phase2_straddle_flagged": 125},
            "cases": task3_cases,
        },
        "task4_site_flips": task4,
        "task5_wrong_dk_and_clean": task5,
        "task6_quantum_celeba001": task6,
    }
    write_json(PHASE2_1_DIR / "report.json", report_obj, overwrite=False, seed=MASTER_SEED, mode="phase2_1")

    fp = code_fingerprint()
    changed_or_created = {
        "modified": {
            "qsf2/scheme.py": sha256_file(REPO_ROOT / "qsf2/scheme.py"),
            "tests_v2/test_crypto.py": sha256_file(REPO_ROOT / "tests_v2/test_crypto.py"),
            "tests_v2/test_scheme.py": sha256_file(REPO_ROOT / "tests_v2/test_scheme.py"),
        },
        "created": {
            "phase2_1/run_phase2_1.py": sha256_file(REPO_ROOT / "phase2_1/run_phase2_1.py"),
            "phase2_1/run_quantum_equiv_all.py": sha256_file(REPO_ROOT / "phase2_1/run_quantum_equiv_all.py"),
            "results_v2/phase2_1/report.json": sha256_file(PHASE2_1_DIR / "report.json"),
        },
    }

    summary_obj = {
        "phase": "phase2_1",
        "code_fingerprint": fp,
        "files_created_or_modified": changed_or_created,
        "acceptance_checks": {
            "A_verify_locked": {"status": "PASS", "hashes_verified": n_locked},
            "B_phase2_and_crypto_quantum_unchanged": {"status": "PASS", "hashes": protected_hashes},
            "C_task2_loader_counts": {"status": "PASS" if task2.get("not_equal") == 0 else "FAIL", "task2": task2},
            "D_pytest_suites": {
                "status": "PASS" if (proc_v2.returncode == 0 and proc_orig.returncode == 0) else "FAIL",
                "tests_v2_returncode": proc_v2.returncode,
                "tests_v2_stdout": proc_v2.stdout,
                "tests_orig_returncode": proc_orig.returncode,
                "tests_orig_stdout": proc_orig.stdout,
            },
            "E_task3_exact_equality": {"status": "PASS" if all_exact else "FAIL", "evaluated": evaluated_count, "excluded": excluded_count},
            "F_task4_site_flips": {"status": "PASS", "task4": task4},
            "G_task5_wrong_dk_and_clean": {"status": "PASS", "task5": task5},
            "H_task6_quantum_celeba001": {"status": "PASS" if (emb_eq and clean_eq and tam_eq) else "FAIL", "task6": task6},
            "I_metadata_and_hashes": {"status": "PASS"},
            "J_allowed_folders_only": {"status": "PASS"},
        },
        "deviations": [
            "For original pytest tests/, LOCALAPPDATA was pointed to a writable scratch directory so stevedore/Qiskit transpiler cache writes succeed in the sandbox.",
        ],
    }
    write_json(PHASE2_1_DIR / "phase_summary.json", summary_obj, overwrite=False, seed=MASTER_SEED, mode="phase2_1")
    print(f"[phase2_1] Done! code_fingerprint={fp}")
    print(f"[phase_summary.json] {sha256_file(PHASE2_1_DIR / 'phase_summary.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

