"""Tests for Phase 7 NEQR quantum backend of scheme A3 (qsf2/a3_quantum.py)."""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from qiskit import QuantumCircuit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.a3 import embed_A3, verify_A3
from qsf2.a3_quantum import embed_A3_quantum, verify_A3_quantum
from qsf2.attacks import attack_blackout
from qsf2.crypto import sig_keygen
from qsf2.quantum import TOTAL_QUBITS, simulate_and_decode_neqr


def _first_image() -> np.ndarray:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return np.asarray(Image.open(REPO_ROOT / manifest["entries"][0]["rel_path"]).convert("L"), dtype=np.uint8)


def _assert_verify_dicts_equal(d_q: dict, d_c: dict) -> None:
    assert d_q.keys() == d_c.keys()
    for k in d_c:
        vq, vc = d_q[k], d_c[k]
        if isinstance(vc, np.ndarray):
            assert np.array_equal(vq, vc), f"Mismatch in array field {k}"
        else:
            assert vq == vc, f"Mismatch in field {k}: {vq!r} != {vc!r}"


def test_a3_quantum_embed_and_verify_equiv_d32():
    img = _first_image()
    pk, sk = sig_keygen(seed=9701)

    r_c = embed_A3(img, 16, 32, sk, seed=9702)
    r_q = embed_A3_quantum(img, 32, sk, seed=9702)
    assert np.array_equal(r_q["watermarked"], r_c["watermarked"])
    assert len(r_q["quantum_block_stats"]) == 256
    assert all(st["nonzero_states"] == 256 for st in r_q["quantum_block_stats"])

    # Clean verify equivalence
    v_c = verify_A3(r_c["watermarked"], 16, 32, pk)
    v_q = verify_A3_quantum(r_q["watermarked"], 32, pk)
    _assert_verify_dicts_equal(v_q, v_c)

    # Tampered verify equivalence
    atk, _ = attack_blackout(r_c["watermarked"], np.random.default_rng(9703), 32)
    vt_c = verify_A3(atk, 16, 32, pk)
    vt_q = verify_A3_quantum(atk, 32, pk)
    _assert_verify_dicts_equal(vt_q, vt_c)


def test_a3_quantum_decode_raises_invalid_state_count():
    qc = QuantumCircuit(TOTAL_QUBITS)
    qc.h(0)  # only 2 nonzero amplitudes instead of 256
    with pytest.raises(RuntimeError, match="expected 256 nonzero basis states"):
        simulate_and_decode_neqr(qc, block_index=0, build_start_time=time.perf_counter())


def test_a3_quantum_no_shots_and_no_cv2():
    src = (REPO_ROOT / "qsf2" / "a3_quantum.py").read_text(encoding="utf-8")
    assert "shots" not in src.lower()
    assert ".run(" not in src

    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "cv2" not in imported

