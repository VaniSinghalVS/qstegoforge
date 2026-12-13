import hashlib
import json
import sys
from pathlib import Path

repo_root = Path(r"D:\VIT\DWS project\qstegoforge_v2")
sys.path.insert(0, str(repo_root))

import io_utils
from io_utils import REPO_ROOT, code_fingerprint, write_json
from verify_locked import verify_locked

PHASE0_DIR = REPO_ROOT / "results_v2" / "phase0"
SEED = 42


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. PSNR cross-check
# ---------------------------------------------------------------------------
locked_psnr_ssim = json.loads((REPO_ROOT / "results" / "psnr_ssim.json").read_text(encoding="utf-8"))
snapshot = json.loads((PHASE0_DIR / "old_pipeline_snapshot.json").read_text(encoding="utf-8"))

locked_index = {
    (r["domain"], r["image_name"], r["embedding_mode"]): r
    for r in locked_psnr_ssim
}
snapshot_index = {
    (r["domain"], r["filename"], r["embedding_mode"]): r
    for r in snapshot["runs"]
}

targets = [("celeba", "001.png"), ("coco", "001.png"), ("documents", "001.png")]
modes = ["classical_spatial", "classical_frequency"]

crosscheck_entries = []
for domain, filename in targets:
    for mode in modes:
        locked_row = locked_index[(domain, filename, mode)]
        snap_row = snapshot_index[(domain, filename, mode)]
        crosscheck_entries.append(
            {
                "domain": domain,
                "filename": filename,
                "embedding_mode": mode,
                "locked_psnr": float(locked_row["psnr"]),
                "locked_ssim": float(locked_row["ssim"]),
                "snapshot_psnr": float(snap_row["psnr"]),
                "snapshot_detection_rate": float(snap_row["detection_rate"]),
            }
        )

crosscheck_obj = {
    "images": [f"{d}/{f}" for d, f in targets],
    "modes": modes,
    "entry_count": len(crosscheck_entries),
    "entries": crosscheck_entries,
}
write_json(
    PHASE0_DIR / "psnr_crosscheck.json",
    crosscheck_obj,
    overwrite=False,
    seed=SEED,
    mode="classical_spatial+classical_frequency",
)

print("=== 1. PSNR CROSS-CHECK ===")
for e in crosscheck_entries:
    print(
        f"{e['domain']}/{e['filename']} [{e['embedding_mode']}]: "
        f"locked_psnr={e['locked_psnr']:.6f}, locked_ssim={e['locked_ssim']:.6f}, "
        f"snapshot_psnr={e['snapshot_psnr']:.6f}, snapshot_dr={e['snapshot_detection_rate']}"
    )

# ---------------------------------------------------------------------------
# 2. Fingerprint scope
# ---------------------------------------------------------------------------
required_excluded = [
    ".venv",
    "liboqs",
    "__pycache__",
    ".pytest_cache",
    "results",
    "results_locked_backup",
    "results_v2",
    "data",
    "datasets",
    "raw_datasets",
]
actual_excluded = sorted(io_utils._EXCLUDED_DIR_NAMES)
included_paths = []
for p in REPO_ROOT.rglob("*.py"):
    if not p.is_file():
        continue
    rel_parts = p.relative_to(REPO_ROOT).parts
    if any(part in io_utils._EXCLUDED_DIR_NAMES for part in rel_parts):
        continue
    included_paths.append(p.relative_to(REPO_ROOT).as_posix())
included_paths.sort()

new_fp = code_fingerprint()
scope_obj = {
    "code_fingerprint": new_fp,
    "file_count": len(included_paths),
    "excluded_folders": actual_excluded,
    "required_excluded_folders": required_excluded,
    "missing_from_required": [d for d in required_excluded if d not in io_utils._EXCLUDED_DIR_NAMES],
    "included_paths": included_paths,
}
write_json(
    PHASE0_DIR / "fingerprint_scope.json",
    scope_obj,
    overwrite=False,
    seed=SEED,
    mode="phase0",
)

print("\n=== 2. FINGERPRINT SCOPE ===")
print(f"file_count={len(included_paths)}")
print(f"excluded_folders={actual_excluded}")
print(f"missing_from_required={scope_obj['missing_from_required']}")
print(f"new_code_fingerprint={new_fp}")

# ---------------------------------------------------------------------------
# 3. env.json check & update (overwrite=True for env.json only)
# ---------------------------------------------------------------------------
env_path = PHASE0_DIR / "env.json"
env_data = json.loads(env_path.read_text(encoding="utf-8"))
had_workaround_before = "env_overrides" in env_data
print("\n=== 3. ENV.JSON BEFORE UPDATE ===")
print(f"LOCALAPPDATA workaround recorded before update: {had_workaround_before}")

if not had_workaround_before:
    env_clean = {k: v for k, v in env_data.items() if k != "_metadata"}
    env_clean["env_overrides"] = {
        "LOCALAPPDATA": {
            "value": r"C:\Users\ASUS\.gemini\antigravity\brain\f327c206-1c16-494c-bdba-9c99563222fb\scratch\localappdata",
            "reason": (
                "In the sandboxed Windows environment, default LOCALAPPDATA is outside the writable workspace; "
                "stevedore (invoked by qiskit.transpiler) stalls in tempfile.NamedTemporaryFile when writing its "
                "entry-point cache there. Pointing LOCALAPPDATA to a writable scratch directory allowed qiskit "
                "transpilation and pytest tests/ to complete."
            ),
        }
    }
    write_json(env_path, env_clean, overwrite=True, seed=SEED, mode="phase0")

env_after = json.loads(env_path.read_text(encoding="utf-8"))
lib_vers = env_after["_metadata"]["library_versions"]
print("=== 3. ENV.JSON FIELDS ===")
print(f"python_version: {env_after['python_version']}")
print(f"python_executable: {env_after['python_executable']}")
print(f"qiskit: {lib_vers.get('qiskit')}")
print(f"qiskit-aer: {lib_vers.get('qiskit-aer')}")
print(f"kyber-py: {lib_vers.get('kyber-py')}")
print(f"numpy: {lib_vers.get('numpy')}")
print(f"cpu_model: {env_after['cpu']['processor']}")
print(f"ram_bytes: {env_after['ram']['total_bytes']} ({env_after['ram']['total_gb']} GB)")
print(f"env_overrides: {json.dumps(env_after.get('env_overrides'))}")

# ---------------------------------------------------------------------------
# 4. Complete file inventory + SHA-256
# ---------------------------------------------------------------------------
print("\n=== 4. FILE INVENTORY (SHA-256) ===")
check_paths = [
    REPO_ROOT / "verify_locked.py",
    REPO_ROOT / "io_utils.py",
    REPO_ROOT / "phase0_run.py",
    REPO_ROOT / "config.py",
    REPO_ROOT / "build_dataset.py",
    REPO_ROOT / "rebuild_coco.py",
    REPO_ROOT / "out_tests.txt",
    REPO_ROOT / "out_timing.txt",
    REPO_ROOT / "results_locked_backup" / "MANIFEST.json",
    PHASE0_DIR / "dataset_hashes.json",
    PHASE0_DIR / "env.json",
    PHASE0_DIR / "baseline_tests.json",
    PHASE0_DIR / "old_pipeline_snapshot.json",
    PHASE0_DIR / "phase_summary.json",
    PHASE0_DIR / "psnr_crosscheck.json",
    PHASE0_DIR / "fingerprint_scope.json",
    REPO_ROOT / "data" / "input" / "test_verifier_freq.png",
    REPO_ROOT / "data" / "input" / "test_verifier_spatial.png",
    REPO_ROOT / "data" / "watermarked" / "test_verifier_freq_watermarked.png",
    REPO_ROOT / "data" / "watermarked" / "test_verifier_spatial_watermarked.png",
    Path(r"C:\Users\ASUS\.gemini\antigravity\brain\f327c206-1c16-494c-bdba-9c99563222fb\scratch\check_phase0.py"),
    Path(__file__),
]
for p in check_paths:
    if p.exists():
        print(f"{p} -> {sha256_file(p)}")
    else:
        print(f"{p} -> MISSING")

# Check __pycache__ and .pytest_cache files created/modified today
print("\n=== CACHE FILES MODIFIED TODAY ===")
for base in [REPO_ROOT / "src" / "__pycache__", REPO_ROOT / "tests" / "__pycache__", REPO_ROOT / "liboqs" / "tests" / "__pycache__", REPO_ROOT / ".pytest_cache"]:
    if base.exists():
        for f in sorted(base.rglob("*")):
            if f.is_file():
                print(f"{f} -> {sha256_file(f)}")
