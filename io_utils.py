"""Safe JSON I/O and code fingerprinting utilities for QStegoForge v2."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_V2_DIR = REPO_ROOT / "results_v2"

_EXCLUDED_DIR_NAMES = {
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "site-packages",
    "liboqs",
    "results",
    "results_locked_backup",
    "results_v2",
    "data",
    "datasets",
    "raw_datasets",
}

_TRACKED_PACKAGES = [
    "numpy",
    "scipy",
    "pillow",
    "opencv-python",
    "scikit-image",
    "qiskit",
    "qiskit-aer",
    "kyber-py",
    "cryptography",
    "matplotlib",
    "psutil",
    "pytest",
]


def code_fingerprint(root: str | Path | None = None) -> str:
    """Compute a deterministic SHA-256 hex digest over all repo .py files sorted by path."""
    base = Path(root).resolve() if root is not None else REPO_ROOT
    py_files: list[tuple[str, Path]] = []
    for p in base.rglob("*.py"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(base).parts
        if any(part in _EXCLUDED_DIR_NAMES for part in rel_parts):
            continue
        py_files.append((p.relative_to(base).as_posix(), p))

    py_files.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    for rel_path, file_path in py_files:
        h.update(rel_path.encode("utf-8"))
        h.update(b"\0")
        h.update(file_path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def get_library_versions() -> dict[str, str]:
    """Return installed versions for key scientific/crypto packages."""
    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def get_run_metadata(seed: int | None = None, mode: str | None = None) -> dict[str, Any]:
    """Build the RULES.md rule 6 metadata block."""
    return {
        "code_fingerprint": code_fingerprint(),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "library_versions": get_library_versions(),
        "seed": seed,
        "mode": mode,
    }


def write_json(
    path: str | Path,
    obj: Any,
    *,
    overwrite: bool = False,
    seed: int | None = None,
    mode: str | None = None,
) -> Path:
    """Write JSON strictly under results_v2/, refusing overwrites unless overwrite=True.

    Automatically attaches the run metadata block from RULES.md rule 6.
    """
    raw_path = Path(path)
    target = raw_path if raw_path.is_absolute() else (REPO_ROOT / raw_path)
    resolved_target = target.resolve()
    resolved_root = RESULTS_V2_DIR.resolve()

    try:
        rel = resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to write outside results_v2/: {path} (resolved: {resolved_target})"
        ) from exc

    if rel == Path("."):
        raise ValueError(f"Target must be a file inside results_v2/, got directory: {path}")

    if resolved_target.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file without overwrite=True: {resolved_target}"
        )

    metadata = get_run_metadata(seed=seed, mode=mode)
    if isinstance(obj, dict):
        payload: dict[str, Any] = dict(obj)
        payload["_metadata"] = metadata
    else:
        payload = {"data": obj, "_metadata": metadata}

    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    resolved_target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return resolved_target

