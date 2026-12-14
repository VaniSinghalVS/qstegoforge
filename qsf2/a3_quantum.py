"""Phase 7: NEQR quantum backend for scheme A3 (s=16, d in {8, 32}).

Representation and equivalence study only: the site selection and bit-flip
decisions are classical (computed via qsf2.a3 / qsf2.sweep); no quantum
advantage is claimed or implied. Uses AerSimulator(method="statevector") only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from qsf2.a3 import _assert_site_accounting, _msg_A3, verify_A3
from qsf2.crypto import sig_sign
from qsf2.hybrid import (
    SIG_BYTES,
    _derive_subseed,
    _encode_framing,
    _validate_image,
    global_digest_masked,
)
from qsf2.hybrid_a2 import VARIANT_A2_ID
from qsf2.quantum import embed_block_neqr, roundtrip_block_neqr
from qsf2.sweep import (
    CRED_STREAM_BITS,
    _cached_sites_and_mask,
    block_digests_masked_s,
    sweep_config,
)

S_QUANTUM = 16
D_SUPPORTED = (8, 32)


def _validate_d(d: int) -> None:
    if d not in D_SUPPORTED:
        raise ValueError(f"a3_quantum supports d in {D_SUPPORTED} at s={S_QUANTUM}, got d={d}")


def embed_A3_quantum(img: np.ndarray, d: int, sk: bytes, seed: int) -> dict[str, Any]:
    """Embed Variant A3 watermark at s=16, d in {8, 32} using block-wise NEQR statevector simulation."""
    _validate_d(d)
    src = _validate_image(img)
    cfg = sweep_config(S_QUANTUM, d)
    pad_sites = _assert_site_accounting(cfg)
    n_blocks = cfg["n_blocks"]
    blocks_per_side = cfg["blocks_per_side"]
    c = cfg["c"]
    d_bytes = cfg["d_bytes"]

    sites, site_mask = _cached_sites_and_mask(S_QUANTUM, d)
    b_digests = block_digests_masked_s(src, site_mask, S_QUANTUM, d_bytes)
    table_bytes = b"".join(b_digests)
    global_d = global_digest_masked(src, site_mask)

    sign_seed = _derive_subseed(seed, b"A3-sign")
    sig = sig_sign(sk, _msg_A3(S_QUANTUM, d, table_bytes, global_d), seed=sign_seed)
    assert len(sig) == SIG_BYTES

    cred_bytes = _encode_framing(VARIANT_A2_ID) + sig
    cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
    cred_padded = np.zeros(n_blocks * c, dtype=np.uint8)
    cred_padded[:CRED_STREAM_BITS] = cred_bits

    watermarked = np.zeros_like(src)
    quantum_stats: list[dict[str, Any]] = []

    for b in range(n_blocks):
        by, bx = divmod(b, blocks_per_side)
        y0, y1 = by * S_QUANTUM, (by + 1) * S_QUANTUM
        x0, x1 = bx * S_QUANTUM, (bx + 1) * S_QUANTUM
        own_bits = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        cred_slice = cred_padded[b * c : (b + 1) * c]
        blk_bits = np.concatenate([own_bits, cred_slice])

        blk_wm, stats = embed_block_neqr(src[y0:y1, x0:x1], sites[b], blk_bits, block_index=b)
        watermarked[y0:y1, x0:x1] = blk_wm
        quantum_stats.append(stats.to_dict())

    assert np.array_equal(watermarked >> 1, src >> 1)
    return {
        "variant": f"A3-s{S_QUANTUM}-d{d}",
        "s": S_QUANTUM,
        "d": d,
        "watermarked": watermarked,
        "quantum_block_stats": quantum_stats,
        "info": {
            "bits_used": cfg["bits_used"],
            "sites_total": cfg["sites_total"],
            "sites_per_block": cfg["sites_per_block"],
            "pad_sites": pad_sites,
            "fraction_pixels_carrying_data": float(cfg["bits_used"] / src.size),
            "fraction_pixels_sites": float(cfg["sites_total"] / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
            "global_digest_hex": global_d.hex(),
        },
    }


def verify_A3_quantum(img: np.ndarray, d: int, pk: bytes) -> dict[str, Any]:
    """NEQR-encode and statevector-decode every 16x16 block, then run classical verify_A3."""
    _validate_d(d)
    rx = _validate_image(img)
    blocks_per_side = rx.shape[0] // S_QUANTUM
    decoded_img = np.zeros_like(rx)

    for by in range(blocks_per_side):
        y0, y1 = by * S_QUANTUM, (by + 1) * S_QUANTUM
        for bx in range(blocks_per_side):
            x0, x1 = bx * S_QUANTUM, (bx + 1) * S_QUANTUM
            b = by * blocks_per_side + bx
            blk_dec, _ = roundtrip_block_neqr(rx[y0:y1, x0:x1], block_index=b)
            decoded_img[y0:y1, x0:x1] = blk_dec

    return verify_A3(decoded_img, S_QUANTUM, d, pk)

