import hashlib
import json
import sys
from pathlib import Path

repo_root = Path(r"D:\VIT\DWS project\qstegoforge_v2")
sys.path.insert(0, str(repo_root))

from io_utils import REPO_ROOT, code_fingerprint, write_json
from verify_locked import verify_locked


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


git_exists = (REPO_ROOT / ".git").exists()
print(f"CHECK_A: .git exists = {git_exists}")

n_hashes = verify_locked()
print(f"CHECK_B: verify_locked() -> {n_hashes} hashes verified")

c1_err = None
try:
    write_json("results/x.json", {"a": 1})
except Exception as e:
    c1_err = f"{type(e).__name__}: {e}"
print(f"CHECK_C1 (outside results_v2): {c1_err}")

c2_err = None
try:
    write_json("results_v2/phase0/env.json", {"a": 1})
except Exception as e:
    c2_err = f"{type(e).__name__}: {e}"
print(f"CHECK_C2 (overwrite=False): {c2_err}")

manifest = json.loads((REPO_ROOT / "datasets/dataset_manifest.json").read_text(encoding="utf-8"))
ds_hashes = json.loads((REPO_ROOT / "results_v2/phase0/dataset_hashes.json").read_text(encoding="utf-8"))
ds_count = len(ds_hashes["entries"])
print(f"CHECK_D: manifest_count={len(manifest)}, dataset_hashes_entry_count={ds_count}")

created_code = ["verify_locked.py", "io_utils.py", "phase0_run.py"]
modified_files = ["config.py", "build_dataset.py", "rebuild_coco.py"]
json_files = [
    "results_locked_backup/MANIFEST.json",
    "results_v2/phase0/dataset_hashes.json",
    "results_v2/phase0/env.json",
    "results_v2/phase0/baseline_tests.json",
    "results_v2/phase0/old_pipeline_snapshot.json",
]

fp = code_fingerprint()
print(f"CHECK_F: code_fingerprint = {fp}")

summary = {
    "phase": "phase0",
    "code_fingerprint": fp,
    "files_created_or_modified": {
        "created": {f: sha256_file(REPO_ROOT / f) for f in created_code},
        "modified": {f: sha256_file(REPO_ROOT / f) for f in modified_files},
        "backup_dir": "results_locked_backup/ (490 copied files + MANIFEST.json, read-only)",
    },
    "json_files_written": {f: sha256_file(REPO_ROOT / f) for f in json_files},
    "acceptance_checks": {
        "A_no_git": {"status": "PASS" if not git_exists else "FAIL", "git_exists": git_exists},
        "B_verify_locked": {"status": "PASS", "hashes_verified": n_hashes},
        "C_write_json_guards": {
            "status": "PASS" if (c1_err and c2_err) else "FAIL",
            "outside_results_v2": c1_err,
            "existing_without_overwrite": c2_err,
        },
        "D_phase0_files_and_counts": {
            "status": "PASS" if len(manifest) == ds_count else "FAIL",
            "manifest_count": len(manifest),
            "dataset_hashes_entry_count": ds_count,
        },
    },
    "deviations": [
        "pytest was not installed in .venv; installed pytest 9.2.0 into .venv to run the existing tests/ suite. Running pytest without a target path collects liboqs/tests/ (C library tests requiring build/ and yaml), so baseline_tests.json ran pytest tests/ -v matching out_tests.txt (6 tests, 6 passed).",
        "In the sandbox environment, LOCALAPPDATA was pointed to a writable scratch directory when invoking qiskit transpiler/stevedore so stevedore plugin cache file creation would not stall.",
    ],
}

write_json("results_v2/phase0/phase_summary.json", summary, overwrite=True, seed=42, mode="phase0")
print("phase_summary.json sha256 =", sha256_file(REPO_ROOT / "results_v2/phase0/phase_summary.json"))

for label, d in [("CREATED", summary["files_created_or_modified"]["created"]), ("MODIFIED", summary["files_created_or_modified"]["modified"]), ("JSON_WRITTEN", summary["json_files_written"])]:
    for k, v in d.items():
        print(f"{label}: {k} -> {v}")
