"""Tests for quantum NEQR equivalence with classical mode (Phase 2 Task 3f)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.crypto import IMG, kem_keygen
from qsf2.quantum import simulate_and_decode_neqr
from qsf2.scheme import embed, verify


def test_neqr_decode_raises_on_invalid_state_count():
    # Superposition over 2 states instead of 256 must raise RuntimeError
    pos = QuantumRegister(8, "pos")
    inten = QuantumRegister(8, "intensity")
    qc = QuantumCircuit(pos, inten)
    qc.h(pos[0])
    with pytest.raises(RuntimeError, match="expected 256 nonzero basis states"):
        simulate_and_decode_neqr(qc, block_index=0, build_start_time=0.0)


def test_quantum_equals_classical_embed_and_verify_clean_and_tampered():
    img = np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    ek, dk = kem_keygen(seed=800)

    res_c = embed(img, ek, seed=801, mode="classical")
    res_q = embed(img, ek, seed=801, mode="quantum")

    assert res_q.ct == res_c.ct
    assert np.array_equal(res_q.watermarked, res_c.watermarked)
    assert len(res_q.info["quantum_block_stats"]) == 256
    assert all(s["nonzero_states"] == 256 for s in res_q.info["quantum_block_stats"])

    # Clean verify equivalence
    ver_clean_c = verify(res_q.watermarked, dk, res_q.ct, mode="classical")
    ver_clean_q = verify(res_q.watermarked, dk, res_q.ct, mode="quantum")
    assert ver_clean_q.fields_equal(ver_clean_c)
    assert ver_clean_q.authentic_strict is True
    assert all(s["nonzero_states"] == 256 for s in ver_clean_q.quantum_block_stats)

    # Tampered verify equivalence (32x32 blackout)
    tampered = res_q.watermarked.copy()
    tampered[32:64, 48:80] = 0
    ver_tam_c = verify(tampered, dk, res_q.ct, mode="classical")
    ver_tam_q = verify(tampered, dk, res_q.ct, mode="quantum")
    assert ver_tam_q.fields_equal(ver_tam_c)
    assert ver_tam_q.authentic_strict is False
    assert all(s["nonzero_states"] == 256 for s in ver_tam_q.quantum_block_stats)

