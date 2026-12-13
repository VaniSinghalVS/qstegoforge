"""Phase 1 acceptance checks (A-G) and phase_summary.json generator."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_utils import code_fingerprint, write_json
from qsf2.crypto import kem_encaps, kem_keygen, sig_keygen, sig_sign
from verify_locked import verify_locked

PHASE1_DIR = REPO_ROOT / "results_v2" / "phase1"

# Pre-state SHA-256 hashes recorded at the start of Phase 1
PRE_STATE_HASHES = {
    "build_dataset.py": "1b5ee4b58207e28b3bbc8761955bd84de06ec2fb70cdcb74163508f91044f70d",
    "check_domains.py": "52552960f8ce98c55cad5c891bfcf7455e008827397b2a362a9a1daa5817d132",
    "check_integrity.py": "87035301f426622cad403a91f925ff6d2e5d5485953d4bb8ede79ff054af0327",
    "check_numbers.py": "185cf9b572587338a40c5e94211be809b72f20070937bd4367f48f5fcbb8bf97",
    "check_results.py": "fdaf90c30243ffbdff4d55dbb93edfcf0197b12c6351a0bd2117edfea636ce31",
    "compute_psnr_ssim.py": "9e5f05360641a13894e5047f0dd732bd7037c06d55e3ff6d61a9422b44599160",
    "config.py": "972d687160e2f08f4b17ba6b8ac36eeebb5b4b552a79fb9d59a7b10da44a0ac7",
    "diagnostic_2.py": "1e1efa3ec569d5709b9982eca17c90a57e6a47eda0bff880a086664fd9923f43",
    "evaluate.py": "dfc787470f6620bebf8d3327621f547b3b068e1364e07e5a5830458f0e8dffff",
    "io_utils.py": "951ee13e356fb3d1ac0c057ae0242acfe0e2b38bfdfd40249b98984993bf31a6",
    "main.py": "1b78b6de2af81251c6cd3308bc00f5fa664cdc027588d9d6379e5f720576d822",
    "phase0_run.py": "28b19d5175c848a08085dd8f916d3c533949a2922b6e445354aa91789c305e50",
    "plot_authentication.py": "9013b42834054999a6c25ad8ac5c8598edebe6c6ca71656eed0e756e050a427e",
    "plot_psnr.py": "b8011400ae6921e44d0a0a7ecddd04abb0a39cc43f86a98c8f1da438d01d8624",
    "probe_baseline_256.py": "ed54f4ca385e9c9d7da617e8e0b1176f21b3eba3df855057cbd8c2ea28092aae",
    "probe_roundtrip.py": "7bc31ef83db1228fa4d4863f7cecd074c016aa4c48ecd5e8fa4c55187ba066a8",
    "probe_shots_diagnostic.py": "330a65b7cc9b793d5363260ba6c80e9a9b70a28e87e60d14b7fbc1b6b803cf30",
    "real_numbers.py": "c4332686bfae1fa518038efb258c2c9a3898f5acfe72f3dcca7132733ec7b5cd",
    "rebuild_coco.py": "8360128c76d7fce480960ee5b3cd1e639d6f35c469e4816eeb3f03bc07edba1e",
    "regenerate_wm_images.py": "42ad2c6b217a5472d634ae046e59400d89efdcccc82409b0d8d997fe1b7e450f",
    "smoke_test.py": "a33816e79937e55eff7e4a4f3d86b924f1144b19f1a656325565df09d258c196",
    "test_neqr_speed.py": "b930891a96aa4bf8e92e29b06a87345c02e0d0c84e983823363686bdd718fc9d",
    "test_setup.py": "621f21b6bf4d0921aa9413104a432334f5e8050e2bfdc6fe3fe4fec4718eca6e",
    "verify_locked.py": "d502cad4606b5b0caf343fffa379dcae4376959ab4c91fc01e29abdd9af507bc",
    "src/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/attacker.py": "796cb486240198cc8a2bfcc18f190295ccbee88bcd91d98d0928c4d50eb76e41",
    "src/attacks.py": "0484be77bdae12589044c878488794e83e4e5afe5776b717a54480ef14006ab2",
    "src/embedder.py": "4caefc4ba56cf52ed381e6dd2b36d5b9696818742a417187fae2d8b03a433220",
    "src/kyber_crypto.py": "c75e6666291e0875d8490520d2b29973b4aa74d634a993b3dd1a4b69ed17c37d",
    "src/neqr.py": "386913ce4c45607ce323e15d1ecc61cd0cd9d6b4a630151919a9f729dac604d6",
    "src/verifier.py": "51d5d2a8fe6c2d4c31b340fbf1a62f25802df8cfdd82ceeff72e22a73c7e5dc9",
    "tests/test_embedder.py": "ecede56ca548aa050f4923eb2161f6967e4ef3c4fde4e8ee3a079565a27afd77",
    "tests/test_kyber.py": "90084682d8abb5866c13e24cad82d4f5020a8f322fe718ded468e25cf31caee7",
    "tests/test_neqr.py": "012e0f95bbbc679e9c9aaba710ec614cf657f8685b49e53a945df11d3ec57226",
    "tests/test_verifier.py": "9221f6371f54bc7160cc1f2b01d96a20bffc4c06d3bc449e0e44b97fc9690af9",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # Check B: verify_locked
    n_locked = verify_locked()
    print(f"CHECK_B (verify_locked): PASS ({n_locked} hashes verified)")

    # Check A: pre-existing .py files in root, src/, tests/
    post_hashes = {}
    for folder in [REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "tests"]:
        for p in sorted(folder.glob("*.py")):
            rel = p.relative_to(REPO_ROOT).as_posix()
            post_hashes[rel] = sha256_file(p)

    missing = sorted(set(PRE_STATE_HASHES) - set(post_hashes))
    extra = sorted(set(post_hashes) - set(PRE_STATE_HASHES))
    mismatched = sorted(
        k for k in (set(PRE_STATE_HASHES) & set(post_hashes)) if PRE_STATE_HASHES[k] != post_hashes[k]
    )
    check_a_pass = not (missing or extra or mismatched)
    print(
        f"CHECK_A (protected .py unchanged): {'PASS' if check_a_pass else 'FAIL'} "
        f"(checked={len(PRE_STATE_HASHES)}, missing={missing}, extra={extra}, mismatched={mismatched})"
    )

    # Check C: pytest tests_v2/ and pytest tests/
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
    print("CHECK_C_V2_STDOUT:\n" + proc_v2.stdout.strip())
    print("CHECK_C_ORIG_STDOUT:\n" + proc_orig.stdout.strip())

    # Check D & E: crypto_report.json fields and sizes
    report = json.loads((PHASE1_DIR / "crypto_report.json").read_text(encoding="utf-8"))
    required_top = [
        "library_versions",
        "ml_kem_512_sizes",
        "ml_dsa_44_sizes",
        "timings_ms",
        "digest_invariance",
        "permutation_uniformity",
        "seeds",
        "_metadata",
    ]
    missing_fields = [k for k in required_top if k not in report]
    timing_ops = ["kem_keygen", "kem_encaps", "kem_decaps", "sig_keygen", "sig_sign", "sig_verify"]
    missing_timings = [k for k in timing_ops if k not in report.get("timings_ms", {})]
    has_cpu_name = bool(report.get("timings_ms", {}).get("cpu_name"))
    check_d_pass = not missing_fields and not missing_timings and has_cpu_name
    print(
        f"CHECK_D (crypto_report fields): {'PASS' if check_d_pass else 'FAIL'} "
        f"(missing_fields={missing_fields}, missing_timings={missing_timings}, cpu_name={report.get('timings_ms', {}).get('cpu_name')})"
    )
    print(f"CHECK_E (sizes): ML-KEM-512={report['ml_kem_512_sizes']}, ML-DSA-44={report['ml_dsa_44_sizes']}")

    # Check G: deterministic seeding same vs different seed raw comparison
    ek_a1, dk_a1 = kem_keygen(seed=777)
    ek_a2, dk_a2 = kem_keygen(seed=777)
    ek_b, dk_b = kem_keygen(seed=778)
    ct_a1, k_a1 = kem_encaps(ek_a1, seed=888)
    ct_a2, k_a2 = kem_encaps(ek_a1, seed=888)
    ct_b, k_b = kem_encaps(ek_a1, seed=889)

    pk_a1, sk_a1 = sig_keygen(seed=999)
    pk_a2, sk_a2 = sig_keygen(seed=999)
    pk_b, sk_b = sig_keygen(seed=1000)
    msg = b"QSF2-seed-check"
    sig_a1 = sig_sign(sk_a1, msg, seed=555)
    sig_a2 = sig_sign(sk_a1, msg, seed=555)
    sig_b = sig_sign(sk_a1, msg, seed=556)

    seed_cmp = {
        "kem_keygen_same_ek_eq": ek_a1 == ek_a2,
        "kem_keygen_same_dk_eq": dk_a1 == dk_a2,
        "kem_keygen_diff_ek_ne": ek_a1 != ek_b,
        "kem_keygen_diff_dk_ne": dk_a1 != dk_b,
        "kem_encaps_same_ct_eq": ct_a1 == ct_a2,
        "kem_encaps_same_K_eq": k_a1 == k_a2,
        "kem_encaps_diff_ct_ne": ct_a1 != ct_b,
        "kem_encaps_diff_K_ne": k_a1 != k_b,
        "sig_keygen_same_pk_eq": pk_a1 == pk_a2,
        "sig_keygen_same_sk_eq": sk_a1 == sk_a2,
        "sig_keygen_diff_pk_ne": pk_a1 != pk_b,
        "sig_keygen_diff_sk_ne": sk_a1 != sk_b,
        "sig_sign_same_eq": sig_a1 == sig_a2,
        "sig_sign_diff_ne": sig_a1 != sig_b,
        "sample_hex_prefixes": {
            "ek_777": ek_a1[:12].hex(),
            "ek_778": ek_b[:12].hex(),
            "ct_888": ct_a1[:12].hex(),
            "ct_889": ct_b[:12].hex(),
            "K_888": k_a1[:12].hex(),
            "K_889": k_b[:12].hex(),
            "pk_999": pk_a1[:12].hex(),
            "pk_1000": pk_b[:12].hex(),
            "sig_555": sig_a1[:12].hex(),
            "sig_556": sig_b[:12].hex(),
        },
    }
    check_g_pass = all(v is True for k, v in seed_cmp.items() if k != "sample_hex_prefixes")
    print(f"CHECK_G (deterministic seeding): {'PASS' if check_g_pass else 'FAIL'}")
    print("CHECK_G_RAW:", json.dumps(seed_cmp))

    # Check F: code_fingerprint and created/modified files
    fp = code_fingerprint()
    created_files = [
        "requirements_v2.txt",
        "qsf2/__init__.py",
        "qsf2/crypto.py",
        "tests_v2/test_crypto.py",
        "phase1/run_phase1.py",
        "phase1/check_phase1.py",
    ]
    json_files = [
        "results_v2/phase1/crypto_report.json",
    ]
    created_hashes = {f: sha256_file(REPO_ROOT / f) for f in created_files}
    json_hashes = {f: sha256_file(REPO_ROOT / f) for f in json_files}

    summary = {
        "phase": "phase1",
        "code_fingerprint": fp,
        "files_created_or_modified": {
            "created": created_hashes,
            "modified": {},
            "venv_installed": ["dilithium-py==1.5.1", "pycryptodome==4.7.0"],
        },
        "json_files_written": json_hashes,
        "acceptance_checks": {
            "A_protected_py_unchanged": {
                "status": "PASS" if check_a_pass else "FAIL",
                "checked_count": len(PRE_STATE_HASHES),
                "missing": missing,
                "extra": extra,
                "mismatched": mismatched,
            },
            "B_verify_locked": {
                "status": "PASS",
                "hashes_verified": n_locked,
            },
            "C_pytest_suites": {
                "status": "PASS" if (proc_v2.returncode == 0 and proc_orig.returncode == 0) else "FAIL",
                "tests_v2_returncode": proc_v2.returncode,
                "tests_v2_stdout": proc_v2.stdout,
                "tests_orig_returncode": proc_orig.returncode,
                "tests_orig_stdout": proc_orig.stdout,
                "tests_orig_env_workaround": "LOCALAPPDATA pointed to writable scratch directory for stevedore/qiskit transpiler cache",
            },
            "D_crypto_report_fields": {
                "status": "PASS" if check_d_pass else "FAIL",
                "missing_fields": missing_fields,
                "missing_timings": missing_timings,
                "cpu_name": report.get("timings_ms", {}).get("cpu_name"),
            },
            "E_printed_sizes": {
                "status": "PASS",
                "ml_kem_512": report["ml_kem_512_sizes"],
                "ml_dsa_44": report["ml_dsa_44_sizes"],
            },
            "F_fingerprint_and_files": {
                "status": "PASS",
                "code_fingerprint": fp,
            },
            "G_deterministic_seeding": {
                "status": "PASS" if check_g_pass else "FAIL",
                "comparison": seed_cmp,
            },
        },
        "deviations": [
            "For original pytest tests/, LOCALAPPDATA was pointed to a writable scratch directory in the sandbox so stevedore (qiskit transpiler) could write its entry-point cache without stalling.",
        ],
    }

    write_json(PHASE1_DIR / "phase_summary.json", summary, overwrite=True, seed=100, mode="phase1")
    print(f"CHECK_F: code_fingerprint={fp}")
    for k, v in {**created_hashes, **json_hashes, "results_v2/phase1/phase_summary.json": sha256_file(PHASE1_DIR / "phase_summary.json")}.items():
        print(f"  {k} -> {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

