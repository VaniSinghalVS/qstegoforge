"""Phase 8 Task 4: Compare regenerated JSONs against committed JSONs.

Ignores ONLY keys that hold timings, timestamps, hostnames, and paths.
Exit code 0 only if there are zero differences; nonzero otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

IGNORED_KEYS = frozenset(
    {
        # Timestamps
        "utc_timestamp",
        "timestamp",
        # Timings
        "timing",
        "embed_ms",
        "verify_ms",
        "embed_mean_ms",
        "embed_sd_ms",
        "verify_mean_ms",
        "verify_sd_ms",
        "elapsed_s",
        "wall_seconds",
        "mean_seconds",
        "transpile_seconds",
        "embed_mean_seconds",
        "verify_mean_seconds",
        "total_seconds",
        "seconds",
        # Hostnames and paths
        "hostname",
        "host",
        "abs_path",
        "executable",
        "sys_executable",
        "repo_root",
        "cwd",
        "model_path",
    }
)


def _compare_values(a: Any, b: Any, path: str, diffs: list[str], float_tol: float = 1e-12) -> None:
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if not math.isclose(float(a), float(b), rel_tol=float_tol, abs_tol=float_tol):
                diffs.append(f"{path}: {a!r} != {b!r}")
            return
        diffs.append(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
        return

    if isinstance(a, dict):
        keys_a = set(a.keys()) - IGNORED_KEYS
        keys_b = set(b.keys()) - IGNORED_KEYS
        for k in sorted(keys_a - keys_b):
            diffs.append(f"{path}.{k}: missing in second")
        for k in sorted(keys_b - keys_a):
            diffs.append(f"{path}.{k}: missing in first")
        for k in sorted(keys_a & keys_b):
            _compare_values(a[k], b[k], f"{path}.{k}", diffs, float_tol=float_tol)
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list len {len(a)} != {len(b)}")
            return
        for idx, (va, vb) in enumerate(zip(a, b)):
            _compare_values(va, vb, f"{path}[{idx}]", diffs, float_tol=float_tol)
    elif isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return
        if not math.isclose(a, b, rel_tol=float_tol, abs_tol=float_tol):
            diffs.append(f"{path}: {a!r} != {b!r}")
    else:
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")


def compare_json_files(path_a: Path, path_b: Path) -> list[str]:
    obj_a = json.loads(path_a.read_text(encoding="utf-8"))
    obj_b = json.loads(path_b.read_text(encoding="utf-8"))
    diffs: list[str] = []
    _compare_values(obj_a, obj_b, "$", diffs)
    return diffs


def compare_paths(target_a: Path, target_b: Path) -> tuple[list[str], list[str]]:
    if target_a.is_file() and target_b.is_file():
        return [target_a.name], compare_json_files(target_a, target_b)

    if target_a.is_dir() and target_b.is_dir():
        files_a = {p.name: p for p in sorted(target_a.glob("*.json"))}
        files_b = {p.name: p for p in sorted(target_b.glob("*.json"))}
        all_diffs: list[str] = []
        for name in sorted(set(files_a.keys()) - set(files_b.keys())):
            all_diffs.append(f"{name}: missing in {target_b}")
        for name in sorted(set(files_b.keys()) - set(files_a.keys())):
            all_diffs.append(f"{name}: missing in {target_a}")
        compared: list[str] = []
        for name in sorted(set(files_a.keys()) & set(files_b.keys())):
            compared.append(name)
            file_diffs = compare_json_files(files_a[name], files_b[name])
            for d in file_diffs:
                all_diffs.append(f"{name}:{d}")
        return compared, all_diffs

    return [], [f"Incompatible targets: {target_a} vs {target_b}"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare JSON files or directories ignoring timing/timestamp/hostname/path keys.")
    parser.add_argument("first", type=Path, help="First JSON file or directory")
    parser.add_argument("second", type=Path, help="Second JSON file or directory")
    args = parser.parse_args()

    print("IGNORED_KEYS:", sorted(IGNORED_KEYS))
    compared, diffs = compare_paths(args.first, args.second)
    print(f"COMPARED_FILES: {compared}")
    if diffs:
        print(f"DIFFERENCES_FOUND ({len(diffs)}):")
        for d in diffs[:50]:
            print(f"  - {d}")
        if len(diffs) > 50:
            print(f"  ... ({len(diffs) - 50} more)")
        return 1
    print("COMPARE_JSON_OK: 0 differences")
    return 0


if __name__ == "__main__":
    sys.exit(main())

