"""Phase 5a: Generic pluggable-signer own-table scheme and keyed classical baselines (W1, W2, W3)."""

from __future__ import annotations

import hashlib
import hmac
import math
from typing import Any

import numpy as np
from Crypto.PublicKey import ECC
from Crypto.Signature import eddsa
from dilithium_py.ml_dsa import ML_DSA_65, ML_DSA_87

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    SUBDIGEST_BITS,
    _seed_to_bytes,
    keyed_permutation,
    sig_keygen as _mldsa44_keygen,
    sig_sign as _mldsa44_sign,
    sig_verify as _mldsa44_verify,
)
from qsf2.hybrid import (
    BLOCKS_PER_SIDE,
    BLOCK_PIXELS,
    FRAMING_BITS,
    FRAMING_BYTES,
    PUBLIC_LAYOUT_KEY,
    _derive_subseed,
    _encode_framing,
    _parse_framing,
    _sites_to_mask,
    _validate_image,
    block_digests_masked,
    mask_canonical,
)

VARIANT_W3_ID = 7

SIGNER_SPECS: dict[str, dict[str, Any]] = {
    "ml-dsa-44": {
        "variant_id": 3,
        "pk_bytes": 1312,
        "sk_bytes": 2560,
        "sig_bytes": 2420,
        "nist_category": 2,
        "quantum_status": "post-quantum (FIPS 204 ML-DSA-44)",
        "msg_tag": b"QSF2-A2-v1",
    },
    "ml-dsa-65": {
        "variant_id": 4,
        "pk_bytes": 1952,
        "sk_bytes": 4032,
        "sig_bytes": 3309,
        "nist_category": 3,
        "quantum_status": "post-quantum (FIPS 204 ML-DSA-65)",
        "msg_tag": b"QSF2-A2-v1-ml-dsa-65",
    },
    "ml-dsa-87": {
        "variant_id": 5,
        "pk_bytes": 2592,
        "sk_bytes": 4896,
        "sig_bytes": 4627,
        "nist_category": 5,
        "quantum_status": "post-quantum (FIPS 204 ML-DSA-87)",
        "msg_tag": b"QSF2-A2-v1-ml-dsa-87",
    },
    "ed25519": {
        "variant_id": 6,
        "pk_bytes": 32,
        "sk_bytes": 32,
        "sig_bytes": 64,
        "nist_category": None,
        "quantum_status": "classical (broken by Shor's algorithm)",
        "msg_tag": b"QSF2-A2-v1-ed25519",
    },
}


def signer_n_sites(signer_name: str) -> int:
    if signer_name not in SIGNER_SPECS:
        raise ValueError(f"Unknown signer: {signer_name!r}")
    sig_len = SIGNER_SPECS[signer_name]["sig_bytes"]
    return SUBDIGEST_BITS + math.ceil((FRAMING_BITS + 8 * sig_len) / N_BLOCKS)


def public_sites_per_block(n_sites: int) -> list[list[int]]:
    if not (1 <= n_sites <= BLOCK_PIXELS):
        raise ValueError(f"n_sites must be in [1, {BLOCK_PIXELS}], got {n_sites}")
    return [
        keyed_permutation(PUBLIC_LAYOUT_KEY, b"A" + b.to_bytes(2, "big"), BLOCK_PIXELS)[:n_sites]
        for b in range(N_BLOCKS)
    ]


def signer_keygen(signer_name: str, seed: int) -> tuple[bytes, bytes]:
    if signer_name == "ml-dsa-44":
        return _mldsa44_keygen(seed=seed)
    if signer_name == "ml-dsa-65":
        zeta = _seed_to_bytes(b"QSF2-sig-keygen-65", seed, 32)
        return ML_DSA_65.key_derive(zeta)
    if signer_name == "ml-dsa-87":
        zeta = _seed_to_bytes(b"QSF2-sig-keygen-87", seed, 32)
        return ML_DSA_87.key_derive(zeta)
    if signer_name == "ed25519":
        seed32 = _seed_to_bytes(b"QSF2-sig-keygen-ed25519", seed, 32)
        key = ECC.construct(curve="ed25519", seed=seed32)
        pk_raw = bytes(key.public_key().export_key(format="raw"))
        return pk_raw, bytes(key.seed)
    raise ValueError(f"Unknown signer: {signer_name!r}")


def _signer_sign(signer_name: str, sk: bytes, msg: bytes, seed: int) -> bytes:
    if signer_name == "ml-dsa-44":
        sign_seed = _derive_subseed(seed, b"A2-sign")
        return _mldsa44_sign(sk, msg, seed=sign_seed)
    if signer_name == "ml-dsa-65":
        rnd = _seed_to_bytes(b"QSF2-sig-sign-65", seed, 32)
        return ML_DSA_65._sign_internal(sk, bytes([0, 0]) + msg, rnd)
    if signer_name == "ml-dsa-87":
        rnd = _seed_to_bytes(b"QSF2-sig-sign-87", seed, 32)
        return ML_DSA_87._sign_internal(sk, bytes([0, 0]) + msg, rnd)
    if signer_name == "ed25519":
        key = ECC.construct(curve="ed25519", seed=sk)
        return bytes(eddsa.new(key, "rfc8032").sign(msg))
    raise ValueError(f"Unknown signer: {signer_name!r}")


def _signer_verify(signer_name: str, pk: bytes, msg: bytes, sig: bytes) -> bool:
    if signer_name == "ml-dsa-44":
        return _mldsa44_verify(pk, msg, sig)
    if signer_name == "ml-dsa-65":
        try:
            return bool(ML_DSA_65.verify(pk, msg, sig))
        except Exception:
            return False
    if signer_name == "ml-dsa-87":
        try:
            return bool(ML_DSA_87.verify(pk, msg, sig))
        except Exception:
            return False
    if signer_name == "ed25519":
        try:
            key = eddsa.import_public_key(pk)
            eddsa.new(key, "rfc8032").verify(msg, sig)
            return True
        except Exception:
            return False
    raise ValueError(f"Unknown signer: {signer_name!r}")


def _generic_msg(signer_name: str, table_bytes: bytes) -> bytes:
    tag = SIGNER_SPECS[signer_name]["msg_tag"]
    return tag + IMG.to_bytes(2, "big") + IMG.to_bytes(2, "big") + hashlib.sha3_256(table_bytes).digest()


def embed_generic(img: np.ndarray, signer_name: str, sk: bytes, seed: int) -> dict[str, Any]:
    """Generic own-table embedder parameterized by signer_name."""
    if signer_name not in SIGNER_SPECS:
        raise ValueError(f"Unknown signer: {signer_name!r}")
    spec = SIGNER_SPECS[signer_name]
    src = _validate_image(img)

    n_sites = signer_n_sites(signer_name)
    cred_per_block = n_sites - SUBDIGEST_BITS
    sites = public_sites_per_block(n_sites)
    site_mask = _sites_to_mask(sites)

    b_digests = block_digests_masked(src, site_mask)
    table_bytes = b"".join(b_digests)

    msg = _generic_msg(signer_name, table_bytes)
    sig = _signer_sign(signer_name, sk, msg, seed)
    assert len(sig) == spec["sig_bytes"]

    cred_bytes = _encode_framing(spec["variant_id"]) + sig
    cred_bits_len = len(cred_bytes) * 8
    cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
    cred_cap = N_BLOCKS * cred_per_block
    cred_padded = np.zeros(cred_cap, dtype=np.uint8)
    cred_padded[:cred_bits_len] = cred_bits

    watermarked = src.copy()
    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        own_bits = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        cred_slice = cred_padded[b * cred_per_block : (b + 1) * cred_per_block]
        blk_bits = np.concatenate([own_bits, cred_slice])
        for j, site in enumerate(sites[b]):
            r, c = divmod(int(site), BLOCK)
            watermarked[y0 + r, x0 + c] = np.uint8(
                (int(watermarked[y0 + r, x0 + c]) & 0xFE) | (int(blk_bits[j]) & 1)
            )

    assert np.array_equal(watermarked >> 1, src >> 1)
    bits_used = N_BLOCKS * SUBDIGEST_BITS + cred_bits_len
    return {
        "variant": signer_name,
        "watermarked": watermarked,
        "info": {
            "bits_used": bits_used,
            "sites_total": N_BLOCKS * n_sites,
            "sites_per_block": n_sites,
            "fraction_pixels_carrying_data": float(bits_used / src.size),
            "fraction_pixels_sites": float((N_BLOCKS * n_sites) / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
        },
    }


def verify_generic(img: np.ndarray, signer_name: str, pk: bytes) -> dict[str, Any]:
    """Generic own-table verifier parameterized by signer_name."""
    if signer_name not in SIGNER_SPECS:
        raise ValueError(f"Unknown signer: {signer_name!r}")
    spec = SIGNER_SPECS[signer_name]
    rx = _validate_image(img)

    n_sites = signer_n_sites(signer_name)
    cred_per_block = n_sites - SUBDIGEST_BITS
    sites = public_sites_per_block(n_sites)
    site_mask = _sites_to_mask(sites)

    table_bits = np.zeros((N_BLOCKS, SUBDIGEST_BITS), dtype=np.uint8)
    cred_bits = np.zeros(N_BLOCKS * cred_per_block, dtype=np.uint8)

    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        for j in range(SUBDIGEST_BITS):
            r, c = divmod(int(sites[b][j]), BLOCK)
            table_bits[b, j] = np.uint8(int(rx[y0 + r, x0 + c]) & 1)
        base = b * cred_per_block
        for j in range(SUBDIGEST_BITS, n_sites):
            r, c = divmod(int(sites[b][j]), BLOCK)
            cred_bits[base + (j - SUBDIGEST_BITS)] = np.uint8(int(rx[y0 + r, x0 + c]) & 1)

    table_bytes = np.packbits(table_bits.reshape(-1), bitorder="big").tobytes()
    cred_stream_bytes_len = FRAMING_BYTES + spec["sig_bytes"]
    cred_stream_bits_len = cred_stream_bytes_len * 8
    cred_bytes = np.packbits(cred_bits[:cred_stream_bits_len], bitorder="big").tobytes()
    pad_bits = cred_bits[cred_stream_bits_len:]

    framing_bytes = cred_bytes[:FRAMING_BYTES]
    sig_bytes = cred_bytes[FRAMING_BYTES:cred_stream_bytes_len]

    framing_ok, framing_detail = _parse_framing(framing_bytes, spec["variant_id"])
    sig_valid = _signer_verify(signer_name, pk, _generic_msg(signer_name, table_bytes), sig_bytes)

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
        "variant": signer_name,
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


# ---------------------------------------------------------------------------
# Keyed classical baselines W1, W2, W3
# ---------------------------------------------------------------------------

def _w_tag(key: bytes, mode: str, b: int, blk_m_bytes: bytes, nonce: bytes = b"") -> bytes:
    if mode == "W1":
        msg = blk_m_bytes
    elif mode == "W2":
        msg = b.to_bytes(2, "big") + blk_m_bytes
    elif mode == "W3":
        msg = nonce + b.to_bytes(2, "big") + blk_m_bytes
    else:
        raise ValueError(mode)
    return hmac.new(key, msg, hashlib.sha256).digest()[:4]


def _embed_w(img: np.ndarray, key: bytes, seed: int, mode: str) -> dict[str, Any]:
    src = _validate_image(img)
    n_sites = 33 if mode == "W3" else 32
    sites = public_sites_per_block(n_sites)
    site_mask = _sites_to_mask(sites)
    m_img = mask_canonical(src, site_mask)

    nonce = b""
    cred_padded = np.zeros(N_BLOCKS, dtype=np.uint8)
    if mode == "W3":
        nonce = _seed_to_bytes(b"QSF2-W3-nonce", seed, 8)
        cred_bytes = _encode_framing(VARIANT_W3_ID) + nonce  # 6 + 8 = 14 bytes = 112 bits
        cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
        cred_padded[: cred_bits.size] = cred_bits

    watermarked = src.copy()
    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK
        blk_m = np.ascontiguousarray(m_img[y0:y1, x0:x1], dtype=np.uint8).tobytes()
        tag = _w_tag(key, mode, b, blk_m, nonce=nonce)
        tag_bits = np.unpackbits(np.frombuffer(tag, dtype=np.uint8), bitorder="big")
        for j in range(SUBDIGEST_BITS):
            r, c = divmod(int(sites[b][j]), BLOCK)
            watermarked[y0 + r, x0 + c] = np.uint8(
                (int(watermarked[y0 + r, x0 + c]) & 0xFE) | (int(tag_bits[j]) & 1)
            )
        if mode == "W3":
            r, c = divmod(int(sites[b][32]), BLOCK)
            watermarked[y0 + r, x0 + c] = np.uint8(
                (int(watermarked[y0 + r, x0 + c]) & 0xFE) | (int(cred_padded[b]) & 1)
            )

    assert np.array_equal(watermarked >> 1, src >> 1)
    bits_used = N_BLOCKS * 32 + (112 if mode == "W3" else 0)
    return {
        "variant": mode,
        "watermarked": watermarked,
        "nonce": nonce if mode == "W3" else None,
        "info": {
            "bits_used": bits_used,
            "sites_total": N_BLOCKS * n_sites,
            "sites_per_block": n_sites,
            "fraction_pixels_carrying_data": float(bits_used / src.size),
            "fraction_pixels_sites": float((N_BLOCKS * n_sites) / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
        },
    }


def _verify_w(img: np.ndarray, key: bytes, mode: str) -> dict[str, Any]:
    rx = _validate_image(img)
    n_sites = 33 if mode == "W3" else 32
    sites = public_sites_per_block(n_sites)
    site_mask = _sites_to_mask(sites)
    m_img = mask_canonical(rx, site_mask)

    nonce = b""
    framing_ok = True
    if mode == "W3":
        cred_bits = np.zeros(N_BLOCKS, dtype=np.uint8)
        for b in range(N_BLOCKS):
            by, bx = divmod(b, BLOCKS_PER_SIDE)
            y0, x0 = by * BLOCK, bx * BLOCK
            r, c = divmod(int(sites[b][32]), BLOCK)
            cred_bits[b] = np.uint8(int(rx[y0 + r, x0 + c]) & 1)
        cred_bytes = np.packbits(cred_bits[:112], bitorder="big").tobytes()
        framing_ok, _ = _parse_framing(cred_bytes[:FRAMING_BYTES], VARIANT_W3_ID)
        nonce = cred_bytes[FRAMING_BYTES:14]

    if mode == "W3" and not framing_ok:
        all_blocks = list(range(N_BLOCKS))
        return {
            "variant": mode,
            "framing_ok": False,
            "flagged_blocks": all_blocks,
            "n_flagged": N_BLOCKS,
            "tamper_map": np.ones((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool),
            "mismatch_counts": np.full((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), SUBDIGEST_BITS, dtype=np.int32),
            "tamper_score": np.ones((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.float64),
            "authentic_strict": False,
        }

    mismatch_counts = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.int32)
    tamper_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
    flagged_blocks: list[int] = []

    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK
        rec_bits = np.zeros(SUBDIGEST_BITS, dtype=np.uint8)
        for j in range(SUBDIGEST_BITS):
            r, c = divmod(int(sites[b][j]), BLOCK)
            rec_bits[j] = np.uint8(int(rx[y0 + r, x0 + c]) & 1)
        blk_m = np.ascontiguousarray(m_img[y0:y1, x0:x1], dtype=np.uint8).tobytes()
        exp_tag = _w_tag(key, mode, b, blk_m, nonce=nonce)
        exp_bits = np.unpackbits(np.frombuffer(exp_tag, dtype=np.uint8), bitorder="big")
        mismatches = int(np.sum(rec_bits != exp_bits))
        mismatch_counts[by, bx] = mismatches
        if mismatches > 0:
            tamper_map[by, bx] = True
            flagged_blocks.append(b)

    return {
        "variant": mode,
        "framing_ok": bool(framing_ok),
        "flagged_blocks": flagged_blocks,
        "n_flagged": len(flagged_blocks),
        "tamper_map": tamper_map,
        "mismatch_counts": mismatch_counts,
        "tamper_score": mismatch_counts.astype(np.float64) / float(SUBDIGEST_BITS),
        "authentic_strict": bool(framing_ok and len(flagged_blocks) == 0),
    }


def embed_W1(img: np.ndarray, key: bytes, seed: int = 0) -> dict[str, Any]:
    return _embed_w(img, key, seed, "W1")


def verify_W1(img: np.ndarray, key: bytes) -> dict[str, Any]:
    return _verify_w(img, key, "W1")


def embed_W2(img: np.ndarray, key: bytes, seed: int = 0) -> dict[str, Any]:
    return _embed_w(img, key, seed, "W2")


def verify_W2(img: np.ndarray, key: bytes) -> dict[str, Any]:
    return _verify_w(img, key, "W2")


def embed_W3(img: np.ndarray, key: bytes, seed: int) -> dict[str, Any]:
    return _embed_w(img, key, seed, "W3")


def verify_W3(img: np.ndarray, key: bytes) -> dict[str, Any]:
    return _verify_w(img, key, "W3")

