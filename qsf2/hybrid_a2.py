"""Phase 4c: Variant A2 (own-block digest layout) for public post-quantum image authentication.

Identical to Variant A in qsf2/hybrid.py in site layout (108 public sites/block),
masked canonicalization M(I, S), framing (48 bits), and ML-DSA-44 signature (2420 bytes),
except each block b stores its OWN 32-bit M-digest in site indices j in 0..31 and
carries 76 bits of the credential stream (framing || ML-DSA-44 signature) in j in 32..107.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    SUBDIGEST_BITS,
    sig_sign,
    sig_verify,
)
from qsf2.hybrid import (
    A_SITES_PER_BLOCK,
    A_TABLE_BYTES,
    A_TOTAL_SITES,
    BLOCKS_PER_SIDE,
    FRAMING_BITS,
    FRAMING_BYTES,
    SIG_BYTES,
    _derive_subseed,
    _encode_framing,
    _parse_framing,
    _sites_to_mask,
    _validate_image,
    block_digests_masked,
    sites_A,
)

VARIANT_A2_ID = 3
A2_TABLE_BITS_PER_BLOCK = SUBDIGEST_BITS  # 32
A2_CRED_BITS_PER_BLOCK = A_SITES_PER_BLOCK - A2_TABLE_BITS_PER_BLOCK  # 76
A2_CRED_STREAM_CAPACITY_BITS = N_BLOCKS * A2_CRED_BITS_PER_BLOCK  # 19456
A2_CRED_STREAM_BYTES = FRAMING_BYTES + SIG_BYTES  # 2426 bytes
A2_CRED_STREAM_BITS = A2_CRED_STREAM_BYTES * 8  # 19408 bits
A2_TOTAL_DATA_BITS = N_BLOCKS * A2_TABLE_BITS_PER_BLOCK + A2_CRED_STREAM_BITS  # 8192 + 19408 = 27600


def _msg_A2(table_bytes: bytes) -> bytes:
    return (
        b"QSF2-A2-v1"
        + IMG.to_bytes(2, "big")
        + IMG.to_bytes(2, "big")
        + hashlib.sha3_256(table_bytes).digest()
    )


def embed_A2(img: np.ndarray, sig_sk: bytes, seed: int) -> dict[str, Any]:
    """Embed Variant A2 (own-block digest + framing + ML-DSA-44 sig) into 256x256 uint8 image."""
    src = _validate_image(img)
    sign_seed = _derive_subseed(seed, b"A2-sign")
    s_a = sites_A()
    site_mask = _sites_to_mask(s_a)

    b_digests = block_digests_masked(src, site_mask)
    table_bytes = b"".join(b_digests)
    assert len(table_bytes) == A_TABLE_BYTES

    msg = _msg_A2(table_bytes)
    sig = sig_sign(sig_sk, msg, seed=sign_seed)
    assert len(sig) == SIG_BYTES

    cred_bytes = _encode_framing(VARIANT_A2_ID) + sig
    assert len(cred_bytes) == A2_CRED_STREAM_BYTES
    cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
    cred_padded = np.zeros(A2_CRED_STREAM_CAPACITY_BITS, dtype=np.uint8)
    cred_padded[:A2_CRED_STREAM_BITS] = cred_bits

    watermarked = src.copy()
    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        own_bits = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        cred_slice = cred_padded[b * A2_CRED_BITS_PER_BLOCK : (b + 1) * A2_CRED_BITS_PER_BLOCK]
        blk_bits = np.concatenate([own_bits, cred_slice])
        assert blk_bits.size == A_SITES_PER_BLOCK

        for j, site in enumerate(s_a[b]):
            r, c = divmod(int(site), BLOCK)
            watermarked[y0 + r, x0 + c] = np.uint8(
                (int(watermarked[y0 + r, x0 + c]) & 0xFE) | (int(blk_bits[j]) & 1)
            )

    assert np.array_equal(watermarked >> 1, src >> 1)

    return {
        "variant": "A2",
        "watermarked": watermarked,
        "info": {
            "bits_used": A2_TOTAL_DATA_BITS,
            "sites_total": A_TOTAL_SITES,
            "sites_per_block": A_SITES_PER_BLOCK,
            "fraction_pixels_carrying_data": float(A2_TOTAL_DATA_BITS / src.size),
            "fraction_pixels_sites": float(A_TOTAL_SITES / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
            "table_sha3_256": hashlib.sha3_256(table_bytes).hexdigest(),
        },
    }


def verify_A2(img: np.ndarray, sig_pk: bytes) -> dict[str, Any]:
    """Verify Variant A2 watermarked image using only issuer ML-DSA public key."""
    rx = _validate_image(img)
    s_a = sites_A()
    site_mask = _sites_to_mask(s_a)

    table_bits = np.zeros((N_BLOCKS, A2_TABLE_BITS_PER_BLOCK), dtype=np.uint8)
    cred_bits = np.zeros(A2_CRED_STREAM_CAPACITY_BITS, dtype=np.uint8)

    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        sites = s_a[b]
        for j in range(A2_TABLE_BITS_PER_BLOCK):
            r, c = divmod(int(sites[j]), BLOCK)
            table_bits[b, j] = np.uint8(int(rx[y0 + r, x0 + c]) & 1)
        base = b * A2_CRED_BITS_PER_BLOCK
        for j in range(A2_TABLE_BITS_PER_BLOCK, A_SITES_PER_BLOCK):
            r, c = divmod(int(sites[j]), BLOCK)
            cred_bits[base + (j - A2_TABLE_BITS_PER_BLOCK)] = np.uint8(int(rx[y0 + r, x0 + c]) & 1)

    table_bytes = np.packbits(table_bits.reshape(-1), bitorder="big").tobytes()
    cred_bytes = np.packbits(cred_bits[:A2_CRED_STREAM_BITS], bitorder="big").tobytes()
    pad_bits = cred_bits[A2_CRED_STREAM_BITS:]

    framing_bytes = cred_bytes[:FRAMING_BYTES]
    sig_bytes = cred_bytes[FRAMING_BYTES:A2_CRED_STREAM_BYTES]

    framing_ok, framing_detail = _parse_framing(framing_bytes, VARIANT_A2_ID)
    sig_valid = sig_verify(sig_pk, _msg_A2(table_bytes), sig_bytes)

    recomputed = block_digests_masked(rx, site_mask)
    mismatch_counts = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.int32)
    tamper_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
    flagged_blocks: list[int] = []

    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        recomp_bits = np.unpackbits(np.frombuffer(recomputed[b], dtype=np.uint8), bitorder="big")
        mismatches = int(np.sum(table_bits[b] != recomp_bits))
        mismatch_counts[by, bx] = mismatches
        if mismatches > 0:
            tamper_map[by, bx] = True
            flagged_blocks.append(b)

    tamper_score = mismatch_counts.astype(np.float64) / float(SUBDIGEST_BITS)
    n_flagged = len(flagged_blocks)
    authentic_strict = bool(sig_valid and framing_ok and n_flagged == 0)

    return {
        "variant": "A2",
        "sig_valid": bool(sig_valid),
        "framing_ok": bool(framing_ok),
        "framing_detail": framing_detail,
        "flagged_blocks": flagged_blocks,
        "n_flagged": int(n_flagged),
        "tamper_map": tamper_map,
        "mismatch_counts": mismatch_counts,
        "tamper_score": tamper_score,
        "authentic_strict": authentic_strict,
        "corrupted_info": {
            "framing_ok": bool(framing_ok),
            "sig_valid": bool(sig_valid),
            "pad_nonzero_bits": int(np.sum(pad_bits != 0)),
            "mismatched_subdigest_blocks": flagged_blocks,
        },
    }

