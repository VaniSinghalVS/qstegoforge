"""Phase 8 Task 3: Aggregate tests_removed_or_relaxed, deviations, and acceptance checks
from every results_v2/*/phase_summary.json, plus the static narrative_not_measured list.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked

NARRATIVE_NOT_MEASURED = [
    "(1) paper Eq. 10/11 CNOT embedding cannot be extracted without the original;",
    "(2) Phase 2 verifier flagged on the D-bit (fixed in Phase 2.1);",
    "(3) A and B/A2 layout caused cross-block false flags and key collapse (fixed in A2, B left as ablation);",
    "(4) A and A2 sign only truncated digests and are adaptively forgeable at about 2^d work (fixed in A3);",
    "(5) A, A2, B and the sweep do not enforce credential pad bits (fixed in A3 only);",
    "(6) variant B loses localization when any ciphertext bit is touched;",
    "(7) credential-only LSB edits are detected but not localized;",
    "(8) the interlace test L3 did not produce an interlaced file.",
]

KNOWN_TEST_CHANGES = [
    {
        "phase": "3a.1",
        "test_file": "tests_v2/test_benchmark.py",
        "what_changed": (
            "Cannot be established from repository files alone: results_v2/phase3a_1/phase_summary.json "
            "contains no tests_removed_or_relaxed or deviations field, and there is no .git history. "
            "Current tests_v2/test_benchmark.py::test_no_qiskit_imported_by_benchmark_modules checks "
            "import sys, qsf2.attacks, qsf2.metrics, qsf2.scheme; assert 'qiskit' not in sys.modules "
            "and 'qiskit_aer' not in sys.modules inside a fresh subprocess, rather than in-process."
        ),
        "reason": (
            "In-process sys.modules checks fail in a full pytest session after earlier quantum tests "
            "(test_quantum_equiv.py / test_a3_quantum.py) load qiskit into sys.modules."
        ),
        "weakened": "unclear",
    },
    {
        "phase": "5b",
        "test_file": "tests_v2/test_sweep.py",
        "what_changed": (
            "In test_non_site_lsb_flips_100_all_12_configs, d=8 was relaxed from requiring 100/100 "
            "detection to allowing authentic_strict==True when d==8 and asserting that the recomputed "
            "8-bit M-digest of the modified block equals the original 8-bit M-digest (a true truncated-digest "
            "collision). Configs with d >= 16 still assert 100/100 detection."
        ),
        "reason": (
            "An 8-bit truncated block digest has an expected collision probability of 2^-8 (~1/256) per "
            "non-site single-pixel flip, so 100 random flips per grid size can hit a genuine 8-bit hash collision."
        ),
        "weakened": True,
    },
    {
        "phase": "6b",
        "test_file": "tests_v2/test_strip.py",
        "what_changed": (
            "In test_operations_deterministic_and_a3_matches_pixel_exactness_10_images, the in-process "
            "assertion `assert 'qiskit' not in sys.modules` / `assert 'qiskit_aer' not in sys.modules` "
            "was replaced by running the same assertion in a clean subprocess importing phase6b.ops, "
            "phase6b.run_strip, and qsf2.a3."
        ),
        "reason": (
            "Running the full pytest tests_v2/ suite in a single Python process loads qiskit during earlier "
            "quantum tests (test_a3_quantum.py, test_quantum_equiv.py), polluting the shared sys.modules."
        ),
        "weakened": False,
    },
]


def _extract_acceptance(data: dict[str, Any]) -> Any:
    for key in ("acceptance_checks", "acceptance", "checks"):
        if key in data:
            return data[key]
    return {"status": data.get("status", "not_recorded_in_phase_summary")}


def main() -> None:
    verify_locked.verify_locked()

    summary_paths = sorted(
        (REPO_ROOT / "results_v2").glob("*/phase_summary.json"),
        key=lambda p: p.parent.name,
    )
    # Exclude results_v2/final/phase_summary.json if re-run after final freeze
    summary_paths = [p for p in summary_paths if p.parent.name != "final"]

    phases: dict[str, Any] = {}
    all_relaxed: list[dict[str, Any]] = []
    all_deviations: list[dict[str, Any]] = []

    for p in summary_paths:
        phase_dir = p.parent.name
        data = json.loads(p.read_text(encoding="utf-8"))
        relaxed = data.get("tests_removed_or_relaxed", [])
        deviations = data.get("deviations", [])
        acceptance = _extract_acceptance(data)

        phases[phase_dir] = {
            "source_file": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "phase_id": data.get("phase", phase_dir),
            "status": data.get("status", "unknown"),
            "tests_removed_or_relaxed": relaxed,
            "deviations": deviations,
            "acceptance_checks": acceptance,
        }
        if relaxed:
            all_relaxed.append({"phase": phase_dir, "items": relaxed})
        if deviations:
            all_deviations.append({"phase": phase_dir, "items": deviations})

    manifest_path = REPO_ROOT / "results_locked_backup" / "MANIFEST.json"
    locked_manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    doc = {
        "phase": "8_final",
        "locked_manifest_sha256": locked_manifest_sha256,
        "n_phase_summaries": len(phases),
        "phases": phases,
        "all_tests_removed_or_relaxed": all_relaxed,
        "all_tests_removed_or_relaxed_note": (
            "all_tests_removed_or_relaxed only reflects what each phase_summary.json reported; "
            "known_test_changes is the authoritative list of test changes."
        ),
        "known_test_changes": KNOWN_TEST_CHANGES,
        "all_deviations": all_deviations,
        "narrative_not_measured": NARRATIVE_NOT_MEASURED,
    }
    io_utils.write_json(
        "results_v2/final/deviations_register.json",
        doc,
        overwrite=True,
        seed=0,
        mode="classical",
    )
    print(f"DEVIATIONS_REGISTER_DONE: {len(phases)} phase summaries", flush=True)


if __name__ == "__main__":
    main()

