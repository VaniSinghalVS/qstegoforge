"""Phase 0.1 finalize: update env.json (cpu.name + library versions) and write final_fingerprint.json."""

from __future__ import annotations

import importlib.metadata
import json
import sys
import winreg
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
from io_utils import code_fingerprint, get_library_versions, write_json
from verify_locked import verify_locked

PHASE0_DIR = REPO_ROOT / "results_v2" / "phase0"
SEED = 42


def get_cpu_marketing_name() -> str:
    key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
        val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(val).strip()


def get_included_paths() -> list[str]:
    paths: list[str] = []
    for p in REPO_ROOT.rglob("*.py"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part in io_utils._EXCLUDED_DIR_NAMES for part in rel_parts):
            continue
        paths.append(p.relative_to(REPO_ROOT).as_posix())
    paths.sort()
    return paths


def main() -> int:
    verified = verify_locked()
    print(f"[verify_locked] OK: {verified} hashes verified.")

    # Step 3: update env.json with cpu.name and extra library versions (overwrite=True for env.json only)
    env_path = PHASE0_DIR / "env.json"
    env_data = json.loads(env_path.read_text(encoding="utf-8"))
    env_clean = {k: v for k, v in env_data.items() if k != "_metadata"}

    cpu_name = get_cpu_marketing_name()
    env_clean.setdefault("cpu", {})
    env_clean["cpu"]["name"] = cpu_name

    lib_versions = get_library_versions()
    # Explicitly ensure requested package keys are present (including Pillow casing)
    extra_versions = {
        "opencv-python": importlib.metadata.version("opencv-python"),
        "scikit-image": importlib.metadata.version("scikit-image"),
        "Pillow": importlib.metadata.version("Pillow"),
        "cryptography": importlib.metadata.version("cryptography"),
    }
    env_clean["library_versions"] = {**lib_versions, **extra_versions}

    write_json(env_path, env_clean, overwrite=True, seed=SEED, mode="phase0")
    print(f"[env.json] Updated cpu.name={cpu_name!r} and library_versions={extra_versions}")

    # Step 4: recompute code_fingerprint() and write final_fingerprint.json
    included_paths = get_included_paths()
    fp = code_fingerprint()
    final_fp_obj = {
        "code_fingerprint": fp,
        "included_file_count": len(included_paths),
        "excluded_folders": sorted(io_utils._EXCLUDED_DIR_NAMES),
        "included_paths": included_paths,
    }
    write_json(
        PHASE0_DIR / "final_fingerprint.json",
        final_fp_obj,
        overwrite=False,
        seed=SEED,
        mode="phase0",
    )
    print(f"[final_fingerprint] code_fingerprint={fp}, included_file_count={len(included_paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
