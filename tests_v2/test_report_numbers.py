"""Tests for Phase 8 report_numbers, deviations_register, and compare_json."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase8.report_numbers import read_source_value, resolve_json_path


def test_report_numbers_provenance_and_exact_resolution():
    rp = REPO_ROOT / "results_v2" / "final" / "report_numbers.json"
    assert rp.exists(), "results_v2/final/report_numbers.json missing"
    data = json.loads(rp.read_text(encoding="utf-8"))
    entries = data["entries"]
    assert len(entries) > 0

    cache: dict[str, dict] = {}
    for e in entries:
        assert "source_file" in e and "json_path" in e
        src = e["source_file"].replace("\\", "/")
        assert not src.startswith("results_v2/phase2/"), f"Disallowed phase2 source: {src}"
        if src not in cache:
            cache[src] = json.loads((REPO_ROOT / src).read_text(encoding="utf-8"))
        resolved = resolve_json_path(cache[src], e["json_path"])
        assert resolved == e["value"], f"{e['name']}: resolved {resolved!r} != stored {e['value']!r}"


def test_report_numbers_script_has_no_disallowed_numeric_literals():
    src_path = REPO_ROOT / "phase8" / "report_numbers.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    index_constant_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, int):
                index_constant_ids.add(id(sl))

    disallowed: list[tuple[int, int | float]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if node.value in (0, 1) or id(node) in index_constant_ids:
                continue
            disallowed.append((node.lineno, node.value))

    assert disallowed == [], f"Disallowed numeric literals in phase8/report_numbers.py: {disallowed}"


def test_phase2_tamper_read_refused():
    with pytest.raises(ValueError):
        read_source_value("results_v2/phase2/report.json", "tamper_smoke", {})


def test_deviations_register_covers_all_phase_summaries():
    reg_path = REPO_ROOT / "results_v2" / "final" / "deviations_register.json"
    assert reg_path.exists(), "results_v2/final/deviations_register.json missing"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))

    expected_dirs = sorted(
        p.parent.name for p in (REPO_ROOT / "results_v2").glob("*/phase_summary.json") if p.parent.name != "final"
    )
    assert sorted(reg["phases"].keys()) == expected_dirs
    assert len(reg["narrative_not_measured"]) == 8
    assert "known_test_changes" in reg
    assert [entry["phase"] for entry in reg["known_test_changes"]] == ["3a.1", "5b", "6b"]
    assert "all_tests_removed_or_relaxed_note" in reg


def test_compare_json_identical_and_deliberate_change():
    src = REPO_ROOT / "results_v2" / "final" / "deviations_register.json"
    assert src.exists()
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        copy_same = tmp / "same.json"
        copy_diff = tmp / "diff.json"
        raw = json.loads(src.read_text(encoding="utf-8"))
        copy_same.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        raw_mod = json.loads(src.read_text(encoding="utf-8"))
        raw_mod["n_phase_summaries"] = int(raw_mod["n_phase_summaries"]) + 1
        copy_diff.write_text(json.dumps(raw_mod, indent=2), encoding="utf-8")

        p_same = subprocess.run(
            [sys.executable, str(REPO_ROOT / "phase8" / "compare_json.py"), str(src), str(copy_same)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_same.returncode == 0, p_same.stdout + p_same.stderr

        p_diff = subprocess.run(
            [sys.executable, str(REPO_ROOT / "phase8" / "compare_json.py"), str(src), str(copy_diff)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_diff.returncode != 0, "compare_json.py should return nonzero on changed copy"

