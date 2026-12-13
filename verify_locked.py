"""Verify that results/ and results_locked_backup/ match MANIFEST.json."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_hashes(root: Path, exclude_names: set[str] | None = None) -> dict[str, str]:
    exclude = exclude_names or set()
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel in exclude:
                continue
            hashes[rel] = _sha256_file(p)
    return hashes


def verify_locked(base_dir: str | Path | None = None) -> int:
    """Recompute SHA-256 hashes of results/ and results_locked_backup/ and compare with MANIFEST.json.

    Raises RuntimeError on any discrepancy. Returns the number of hashes verified.
    """
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
    results_dir = root / "results"
    backup_dir = root / "results_locked_backup"
    manifest_path = backup_dir / "MANIFEST.json"

    if not manifest_path.is_file():
        raise RuntimeError(f"Missing manifest: {manifest_path}")
    if not results_dir.is_dir():
        raise RuntimeError(f"Missing results directory: {results_dir}")
    if not backup_dir.is_dir():
        raise RuntimeError(f"Missing backup directory: {backup_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = manifest.get("files", {})
    if not expected:
        raise RuntimeError("MANIFEST.json contains no file entries")

    errors: list[str] = []
    for label, target_dir, exclude in [
        ("results", results_dir, set()),
        ("results_locked_backup", backup_dir, {"MANIFEST.json"}),
    ]:
        actual = _collect_hashes(target_dir, exclude_names=exclude)
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        mismatched = sorted(k for k in (set(expected) & set(actual)) if actual[k] != expected[k])
        for k in missing:
            errors.append(f"[{label}] missing: {k}")
        for k in extra:
            errors.append(f"[{label}] extra: {k}")
        for k in mismatched:
            errors.append(f"[{label}] hash mismatch: {k}")

    if errors:
        raise RuntimeError("Locked results verification failed:\n" + "\n".join(errors[:20]))

    return len(expected)


def main() -> int:
    try:
        count = verify_locked()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"OK: {count} hashes verified in results/ and results_locked_backup/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

