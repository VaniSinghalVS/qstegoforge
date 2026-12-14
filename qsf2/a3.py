"""Phase 5c: Variant A3 — signs global digest D and enforces credential pad-bit zero check."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from qsf2.crypto import IMG, sig_sign, sig_verify
from qsf2.hybrid import (
    FRAMING_BITS,
    FRAMING_BYTES,
    SIG_BYTES,
    _derive_subseed,
    _encode_framing,
    _parse_framing,
    _validate_image,
    global_digest_masked,
)
from qsf2.hybrid_a2 import VARIANT_A2_ID
from qsf2.sweep import (
    CRED_STREAM_BITS,
    CRED_STREAM_BYTES,
    _cached_sites_and_mask,
    block_digests_masked_s,
    sweep_config,
)


def _msg_A3(s: int, d: int, table_bytes: bytes, global_d: bytes) -> bytes:
    tag = f"QSF2-A3-v1-s{s}-d{d}".encode("ascii")
    return (
        tag
        + IMG.to_bytes(2, "big")
        + IMG.to_bytes(2, "big")
        + hashlib.sha3_256(table_bytes).digest()
        + global_d
    )


def _assert_site_accounting(cfg: dict[str, int]) -> int:
    n_blocks = cfg["n_blocks"]
    c = cfg["c"]
    d = cfg["d"]
    table_sites = n_blocks * d
    cred_sites = n_blocks * c
    pad_sites = cred_sites - CRED_STREAM_BITS
    assert pad_sites >= 0
    assert table_sites + FRAMING_BITS + (SIG_BYTES * 8) + pad_sites == cfg["sites_total"]
    return pad_sites


def embed_A3(img: np.ndarray, s: int, d: int, sk: bytes, seed: int) -> dict[str, Any]:
    """Embed Variant A3 watermark with block size s, digest bits d, and global digest D signed."""
    src = _validate_image(img)
    cfg = sweep_config(s, d)
    pad_sites = _assert_site_accounting(cfg)
    n_blocks = cfg["n_blocks"]
    blocks_per_side = cfg["blocks_per_side"]
    c = cfg["c"]
    d_bytes = cfg["d_bytes"]

    sites, site_mask = _cached_sites_and_mask(s, d)
    b_digests = block_digests_masked_s(src, site_mask, s, d_bytes)
    table_bytes = b"".join(b_digests)
    global_d = global_digest_masked(src, site_mask)

    sign_seed = _derive_subseed(seed, b"A3-sign")
    sig = sig_sign(sk, _msg_A3(s, d, table_bytes, global_d), seed=sign_seed)
    assert len(sig) == SIG_BYTES

    cred_bytes = _encode_framing(VARIANT_A2_ID) + sig
    cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
    cred_padded = np.zeros(n_blocks * c, dtype=np.uint8)
    cred_padded[:CRED_STREAM_BITS] = cred_bits

    watermarked = src.copy()
    for b in range(n_blocks):
        by, bx = divmod(b, blocks_per_side)
        y0, x0 = by * s, bx * s
        own_bits = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        cred_slice = cred_padded[b * c : (b + 1) * c]
        blk_bits = np.concatenate([own_bits, cred_slice])
        for j, off in enumerate(sites[b]):
            r, col = divmod(int(off), s)
            watermarked[y0 + r, x0 + col] = np.uint8(
                (int(watermarked[y0 + r, x0 + col]) & 0xFE) | (int(blk_bits[j]) & 1)
            )

    assert np.array_equal(watermarked >> 1, src >> 1)
    return {
        "variant": f"A3-s{s}-d{d}",
        "s": s,
        "d": d,
        "watermarked": watermarked,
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


def verify_A3(img: np.ndarray, s: int, d: int, pk: bytes) -> dict[str, Any]:
    """Verify Variant A3 watermarked image using only issuer ML-DSA public key pk."""
    rx = _validate_image(img)
    cfg = sweep_config(s, d)
    _assert_site_accounting(cfg)
    n_blocks = cfg["n_blocks"]
    blocks_per_side = cfg["blocks_per_side"]
    c = cfg["c"]
    d_bytes = cfg["d_bytes"]
    sites_per_block = cfg["sites_per_block"]

    sites, site_mask = _cached_sites_and_mask(s, d)

    table_bits = np.zeros((n_blocks, d), dtype=np.uint8)
    cred_bits = np.zeros(n_blocks * c, dtype=np.uint8)

    for b in range(n_blocks):
        by, bx = divmod(b, blocks_per_side)
        y0, x0 = by * s, bx * s
        blk_sites = sites[b]
        for j in range(d):
            r, col = divmod(int(blk_sites[j]), s)
            table_bits[b, j] = np.uint8(int(rx[y0 + r, x0 + col]) & 1)
        base = b * c
        for j in range(d, sites_per_block):
            r, col = divmod(int(blk_sites[j]), s)
            cred_bits[base + (j - d)] = np.uint8(int(rx[y0 + r, x0 + col]) & 1)

    table_bytes = np.packbits(table_bits.reshape(-1), bitorder="big").tobytes()
    cred_bytes = np.packbits(cred_bits[:CRED_STREAM_BITS], bitorder="big").tobytes()
    pad_bits = cred_bits[CRED_STREAM_BITS:]

    framing_bytes = cred_bytes[:FRAMING_BYTES]
    sig_bytes = cred_bytes[FRAMING_BYTES:CRED_STREAM_BYTES]

    framing_header_ok, framing_detail = _parse_framing(framing_bytes, VARIANT_A2_ID)
    pad_ok = bool(np.all(pad_bits == 0))
    framing_ok = bool(framing_header_ok and pad_ok)

    d_recomp = global_digest_masked(rx, site_mask)
    sig_valid = sig_verify(pk, _msg_A3(s, d, table_bytes, d_recomp), sig_bytes)

    recomputed = block_digests_masked_s(rx, site_mask, s, d_bytes)
    mismatch_counts = np.zeros((blocks_per_side, blocks_per_side), dtype=np.int32)
    tamper_map = np.zeros((blocks_per_side, blocks_per_side), dtype=bool)
    flagged_blocks: list[int] = []

    for b in range(n_blocks):
        by, bx = divmod(b, blocks_per_side)
        recomp_bits = np.unpackbits(np.frombuffer(recomputed[b], dtype=np.uint8), bitorder="big")
        mismatches = int(np.sum(table_bits[b] != recomp_bits))
        mismatch_counts[by, bx] = mismatches
        if mismatches > 0:
            tamper_map[by, bx] = True
            flagged_blocks.append(b)

    flagged_pixel_mask = np.repeat(np.repeat(tamper_map, s, axis=0), s, axis=1)
    tamper_score = mismatch_counts.astype(np.float64) / float(d)
    n_flagged = len(flagged_blocks)
    authentic_strict = bool(sig_valid and framing_ok and pad_ok and n_flagged == 0)

    return {
        "variant": f"A3-s{s}-d{d}",
        "s": s,
        "d": d,
        "sig_valid": bool(sig_valid),
        "framing_ok": framing_ok,
        "framing_detail": framing_detail,
        "pad_ok": pad_ok,
        "flagged_blocks": flagged_blocks,
        "n_flagged": int(n_flagged),
        "tamper_map": tamper_map,
        "flagged_pixel_mask": flagged_pixel_mask,
        "mismatch_counts": mismatch_counts,
        "tamper_score": tamper_score,
        "authentic_strict": authentic_strict,
        "corrupted_info": {
            "framing_header_ok": bool(framing_header_ok),
            "pad_ok": pad_ok,
            "sig_valid": bool(sig_valid),
            "pad_nonzero_bits": int(np.sum(pad_bits != 0)),
            "mismatched_subdigest_blocks": flagged_blocks,
        },
    }

