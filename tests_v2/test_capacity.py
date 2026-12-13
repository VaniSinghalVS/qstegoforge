"""Tests for Phase 2B capacity and layout feasibility model."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    PAYLOAD_BITS_PER_BLOCK,
    block_sites,
    global_digest,
    kem_encaps,
    kem_keygen,
    sig_keygen,
    sig_sign,
    sig_verify,
)


def test_pqc_credential_sizes_and_signature_binding():
    with Image.open(REPO_ROOT / "datasets" / "celeba" / "001.png") as im:
        img = np.asarray(im.convert("L"), dtype=np.uint8)

    ek, dk = kem_keygen(seed=3001)
    ct, _ = kem_encaps(ek, seed=3002)
    pk, sk = sig_keygen(seed=3003)

    msg = global_digest(img) + hashlib.sha3_256(ct).digest() + b"QSF2-v1"
    sig = sig_sign(sk, msg, seed=3004)

    assert sig_verify(pk, msg, sig) is True
    assert len(ek) == 800
    assert len(dk) == 1632
    assert len(ct) == 768
    assert len(pk) == 1312
    assert len(sk) == 2560
    assert len(sig) == 2420


def test_capacity_budget_and_layout_n256_v3():
    ct_bits = 768 * 8
    sig_bits = 2420 * 8
    framing_bits = 48
    v1_bits = N_BLOCKS * PAYLOAD_BITS_PER_BLOCK
    v3_bits = v1_bits + framing_bits + ct_bits + sig_bits

    assert v1_bits == 8448
    assert v3_bits == 34000
    assert v3_bits / (IMG * IMG) <= 1.0

    # N=128 has only 64 blocks (< 256 global digest bits)
    blocks_128 = (128 // BLOCK) ** 2
    assert blocks_128 == 64
    assert blocks_128 < 256

    # Per-block even distribution for N=256 V3
    extra_bits = v3_bits - v1_bits
    base, rem = divmod(extra_bits, N_BLOCKS)
    per_block = [PAYLOAD_BITS_PER_BLOCK + base + (1 if b < rem else 0) for b in range(N_BLOCKS)]
    assert sum(per_block) == v3_bits
    assert all(u <= BLOCK * BLOCK for u in per_block)
    assert math.ceil(extra_bits / N_BLOCKS) == 100

    ek, _ = kem_keygen(seed=3001)
    _, K = kem_encaps(ek, seed=3002)
    for b in range(N_BLOCKS):
        sites = block_sites(K, b)
        assert len(sites) == 33
        assert 256 - len(sites) == 223

