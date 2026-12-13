"""Phase 5b: Generalized Variant A2 parameterized by block size s and digest length d."""

from __future__ import annotations

import functools
import hashlib
import math
from typing import Any

import numpy as np

from qsf2.crypto import IMG, keyed_permutation, sig_sign, sig_verify
from qsf2.hybrid import (
    FRAMING_BITS,
    FRAMING_BYTES,
    PUBLIC_LAYOUT_KEY,
    SIG_BYTES,
    _derive_subseed,
    _encode_framing,
    _parse_framing,
    _validate_image,
    mask_canonical,
)
from qsf2.hybrid_a2 import VARIANT_A2_ID

CRED_STREAM_BITS = FRAMING_BITS + SIG_BYTES * 8  # 19408 bits
CRED_STREAM_BYTES = FRAMING_BYTES + SIG_BYTES  # 2426 bytes


def sweep_config(s: int, d: int) -> dict[str, int]:
    """Compute and validate grid/capacity parameters for block size s and digest bits d."""
    if s <= 0 or IMG % s != 0:
        raise ValueError(f"Infeasible configuration (s={s}, d={d}): s must divide {IMG}")
    if d <= 0 or d % 8 != 0 or d > 256:
        raise ValueError(f"Infeasible configuration (s={s}, d={d}): d must be a positive multiple of 8 <= 256")
    blocks_per_side = IMG // s
    n_blocks = blocks_per_side * blocks_per_side
    block_pixels = s * s
    c = math.ceil(CRED_STREAM_BITS / n_blocks)
    sites_per_block = d + c
    if sites_per_block > block_pixels:
        raise ValueError(
            f"Infeasible configuration (s={s}, d={d}): requires {sites_per_block} sites/block "
            f"(d={d} + c={c}) > s*s={block_pixels}"
        )
    return {
        "s": s,
        "d": d,
        "d_bytes": d // 8,
        "blocks_per_side": blocks_per_side,
        "n_blocks": n_blocks,
        "block_pixels": block_pixels,
        "c": c,
        "sites_per_block": sites_per_block,
        "sites_total": n_blocks * sites_per_block,
        "bits_used": n_blocks * d + CRED_STREAM_BITS,
    }


@functools.lru_cache(maxsize=16)
def _cached_sites_and_mask(s: int, d: int) -> tuple[tuple[tuple[int, ...], ...], np.ndarray]:
    cfg = sweep_config(s, d)
    n_blocks = cfg["n_blocks"]
    block_pixels = cfg["block_pixels"]
    sites_per_block = cfg["sites_per_block"]
    blocks_per_side = cfg["blocks_per_side"]
    sites = tuple(
        tuple(keyed_permutation(PUBLIC_LAYOUT_KEY, b"A" + b.to_bytes(2, "big"), block_pixels)[:sites_per_block])
        for b in range(n_blocks)
    )
    mask = np.zeros((IMG, IMG), dtype=bool)
    for b, blk_sites in enumerate(sites):
        by, bx = divmod(b, blocks_per_side)
        y0, x0 = by * s, bx * s
        for off in blk_sites:
            r, c = divmod(int(off), s)
            mask[y0 + r, x0 + c] = True
    mask.setflags(write=False)
    return sites, mask


def sweep_sites(s: int, d: int) -> list[list[int]]:
    """Return first (d + c) offsets in 0..s*s-1 for each block using the A2 public layout key."""
    sites, _ = _cached_sites_and_mask(s, d)
    return [list(blk) for blk in sites]


def sites_to_mask_s(per_block_sites: list[list[int]], s: int) -> np.ndarray:
    blocks_per_side = IMG // s
    mask = np.zeros((IMG, IMG), dtype=bool)
    for b, sites in enumerate(per_block_sites):
        by, bx = divmod(b, blocks_per_side)
        y0, x0 = by * s, bx * s
        for off in sites:
            r, c = divmod(int(off), s)
            mask[y0 + r, x0 + c] = True
    return mask


def block_digests_masked_s(img: np.ndarray, site_mask: np.ndarray, s: int, d_bytes: int) -> list[bytes]:
    """Compute d_bytes SHA3-256 sub-digest over M(I, S) for each s x s block row-major."""
    m = mask_canonical(img, site_mask)
    blocks_per_side = IMG // s
    digests: list[bytes] = []
    for by in range(blocks_per_side):
        y0, y1 = by * s, (by + 1) * s
        for bx in range(blocks_per_side):
            x0, x1 = bx * s, (bx + 1) * s
            b = by * blocks_per_side + bx
            blk = np.ascontiguousarray(m[y0:y1, x0:x1], dtype=np.uint8)
            digests.append(
                hashlib.sha3_256(b"QSF2-block" + b.to_bytes(2, "big") + blk.tobytes()).digest()[:d_bytes]
            )
    return digests


def _msg_sweep(s: int, d: int, table_bytes: bytes) -> bytes:
    tag = b"QSF2-A2-v1" if (s == 16 and d == 32) else f"QSF2-A2-v1-s{s}-d{d}".encode("ascii")
    return tag + IMG.to_bytes(2, "big") + IMG.to_bytes(2, "big") + hashlib.sha3_256(table_bytes).digest()


def embed_sweep(img: np.ndarray, s: int, d: int, sk: bytes, seed: int) -> dict[str, Any]:
    """Embed generalized A2 watermark with block size s and digest length d bits."""
    src = _validate_image(img)
    cfg = sweep_config(s, d)
    n_blocks = cfg["n_blocks"]
    blocks_per_side = cfg["blocks_per_side"]
    c = cfg["c"]
    d_bytes = cfg["d_bytes"]

    sites, site_mask = _cached_sites_and_mask(s, d)
    b_digests = block_digests_masked_s(src, site_mask, s, d_bytes)
    table_bytes = b"".join(b_digests)

    sign_seed = _derive_subseed(seed, b"A2-sign")
    sig = sig_sign(sk, _msg_sweep(s, d, table_bytes), seed=sign_seed)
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
        "variant": f"A2-s{s}-d{d}",
        "s": s,
        "d": d,
        "watermarked": watermarked,
        "info": {
            "bits_used": cfg["bits_used"],
            "sites_total": cfg["sites_total"],
            "sites_per_block": cfg["sites_per_block"],
            "fraction_pixels_carrying_data": float(cfg["bits_used"] / src.size),
            "fraction_pixels_sites": float(cfg["sites_total"] / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
        },
    }


def verify_sweep(img: np.ndarray, s: int, d: int, pk: bytes) -> dict[str, Any]:
    """Verify generalized A2 watermarked image with block size s and digest length d bits."""
    rx = _validate_image(img)
    cfg = sweep_config(s, d)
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

    framing_ok, framing_detail = _parse_framing(framing_bytes, VARIANT_A2_ID)
    sig_valid = sig_verify(pk, _msg_sweep(s, d, table_bytes), sig_bytes)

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
    authentic_strict = bool(sig_valid and framing_ok and n_flagged == 0)

    return {
        "variant": f"A2-s{s}-d{d}",
        "s": s,
        "d": d,
        "sig_valid": bool(sig_valid),
        "framing_ok": bool(framing_ok),
        "framing_detail": framing_detail,
        "flagged_blocks": flagged_blocks,
        "n_flagged": int(n_flagged),
        "tamper_map": tamper_map,
        "flagged_pixel_mask": flagged_pixel_mask,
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
