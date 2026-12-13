"""Seeded roundtrip tests for ML-KEM-512 and ML-DSA-44 in qsf2.crypto (Phase 2 Task 0b)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dilithium_py.ml_dsa import ML_DSA_44
from kyber_py.ml_kem import ML_KEM_512

from qsf2.crypto import kem_decaps, kem_encaps, kem_keygen, sig_keygen, sig_sign, sig_verify


def test_seeded_kem_encaps_decaps_roundtrip():
    for kg_seed, enc_seed in [(1, 10), (42, 43), (2025, 2026)]:
        ek, dk = kem_keygen(seed=kg_seed)
        ct, k_enc = kem_encaps(ek, seed=enc_seed)
        k_dec = kem_decaps(dk, ct)
        k_lib = ML_KEM_512.decaps(dk, ct)
        assert k_dec == k_enc
        assert k_lib == k_enc


def test_seeded_sig_sign_passes_unseeded_library_verify():
    msg = b"QStegoForge-v2-seeded-roundtrip-message"
    for kg_seed, sig_seed in [(1, 10), (42, 43), (2025, 2026)]:
        pk, sk = sig_keygen(seed=kg_seed)
        sig = sig_sign(sk, msg, seed=sig_seed)
        assert sig_verify(pk, msg, sig) is True
        assert ML_DSA_44.verify(pk, msg, sig) is True

