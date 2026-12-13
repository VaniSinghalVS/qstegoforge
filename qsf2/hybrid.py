"""Phase 4a: Hybrid post-quantum image authentication with site-masked canonicalization.

Implements two classical substitution-embedding constructions over 256x256 uint8
grayscale images (16x16 blocks, 256 blocks row-major):
  - Variant A (public, no KEM): 108 public sites/block carrying framing,
    plaintext 256x32-bit sub-digest table, and an ML-DSA-44 signature.
  - Variant B (designated verifier, KEM-keyed): 100 public credential sites/block
    carrying framing, ML-KEM-512 ciphertext, and an ML-DSA-44 signature, plus
    33 KEM-keyed payload sites/block disjoint from the credential sites.

Canonicalization M(I, S) clears bit-plane 0 ONLY at pixels in the site set S;
all non-site pixels retain their LSB so non-site LSB tampering is detected.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    PAYLOAD_BITS_PER_BLOCK,
    SUBDIGEST_BITS,
    decrypt_payload,
    encrypt_payload,
    kem_decaps,
    kem_encaps,
    keyed_permutation,
    sig_sign,
    sig_verify,
)

BLOCKS_PER_SIDE = IMG // BLOCK  # 16
BLOCK_PIXELS = BLOCK * BLOCK  # 256

PUBLIC_LAYOUT_KEY = hashlib.sha3_256(b"QSF2-public-layout-v1").digest()

FRAMING_MAGIC = 0x5153  # "QS"
FRAMING_VERSION = 1
VARIANT_A_ID = 1
VARIANT_B_ID = 2
FRAMING_BITS = 48
FRAMING_BYTES = 6

A_SITES_PER_BLOCK = 108
A_TOTAL_SITES = N_BLOCKS * A_SITES_PER_BLOCK  # 27648
A_TABLE_BYTES = N_BLOCKS * 4  # 1024
SIG_BYTES = 2420  # ML-DSA-44 signature size
A_STREAM_BYTES = FRAMING_BYTES + A_TABLE_BYTES + SIG_BYTES  # 3450 bytes = 27600 bits
A_STREAM_BITS = A_STREAM_BYTES * 8  # 27600

B_CRED_SITES_PER_BLOCK = 100
B_TOTAL_CRED_SITES = N_BLOCKS * B_CRED_SITES_PER_BLOCK  # 25600
B_PAYLOAD_SITES_PER_BLOCK = PAYLOAD_BITS_PER_BLOCK  # 33
B_TOTAL_SITES_PER_BLOCK = B_CRED_SITES_PER_BLOCK + B_PAYLOAD_SITES_PER_BLOCK  # 133
CT_BYTES = 768  # ML-KEM-512 ciphertext size
B_STREAM_BYTES = FRAMING_BYTES + CT_BYTES + SIG_BYTES  # 3194 bytes = 25552 bits
B_STREAM_BITS = B_STREAM_BYTES * 8  # 25552


def _validate_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.shape != (IMG, IMG):
        raise ValueError(f"Expected ({IMG}, {IMG}) 2D grayscale image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, got dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _derive_subseed(seed: int, purpose: bytes) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    s_int = int(seed)
    s_bytes = s_int.to_bytes((s_int.bit_length() + 8) // 8 or 1, "big", signed=True)
    digest = hashlib.sha3_256(b"QSF2-hybrid-seed|" + purpose + b"|" + s_bytes).digest()
    return int.from_bytes(digest[:8], "big")


def _encode_framing(variant_id: int) -> bytes:
    return (
        FRAMING_MAGIC.to_bytes(2, "big")
        + bytes([FRAMING_VERSION, variant_id])
        + b"\x00\x00"
    )


def _parse_framing(raw_6: bytes, expected_variant: int) -> tuple[bool, dict[str, Any]]:
    if len(raw_6) != FRAMING_BYTES:
        return False, {"error": "invalid_length"}
    magic = int.from_bytes(raw_6[0:2], "big")
    version = raw_6[2]
    variant = raw_6[3]
    reserved = int.from_bytes(raw_6[4:6], "big")
    ok = (
        magic == FRAMING_MAGIC
        and version == FRAMING_VERSION
        and variant == expected_variant
        and reserved == 0
    )
    return ok, {
        "magic": magic,
        "version": version,
        "variant": variant,
        "reserved": reserved,
    }


def _sites_to_mask(per_block_sites: list[list[int]]) -> np.ndarray:
    if len(per_block_sites) != N_BLOCKS:
        raise ValueError(f"Expected {N_BLOCKS} blocks, got {len(per_block_sites)}")
    mask = np.zeros((IMG, IMG), dtype=bool)
    for b, sites in enumerate(per_block_sites):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        for s in sites:
            r, c = divmod(int(s), BLOCK)
            mask[y0 + r, x0 + c] = True
    return mask


def mask_canonical(img: np.ndarray, site_mask: np.ndarray) -> np.ndarray:
    """Return M(I, S): img with bit-plane 0 cleared ONLY at pixels where site_mask is True."""
    src = _validate_image(img)
    sm = np.asarray(site_mask, dtype=bool)
    if sm.shape != (IMG, IMG):
        raise ValueError(f"Expected ({IMG}, {IMG}) site_mask, got {sm.shape}")
    out = src.copy()
    out[sm] &= np.uint8(0xFE)
    return np.ascontiguousarray(out, dtype=np.uint8)


def global_digest_masked(img: np.ndarray, site_mask: np.ndarray) -> bytes:
    """Compute SHA3-256(b'QSF2-global' + M(I, S).tobytes())."""
    m = mask_canonical(img, site_mask)
    return hashlib.sha3_256(b"QSF2-global" + m.tobytes()).digest()


def block_digests_masked(img: np.ndarray, site_mask: np.ndarray) -> list[bytes]:
    """Compute 4-byte SHA3-256 sub-digest over M(I, S) for each 16x16 block row-major."""
    m = mask_canonical(img, site_mask)
    digests: list[bytes] = []
    for by in range(BLOCKS_PER_SIDE):
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        for bx in range(BLOCKS_PER_SIDE):
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            b = by * BLOCKS_PER_SIDE + bx
            blk = np.ascontiguousarray(m[y0:y1, x0:x1], dtype=np.uint8)
            d = hashlib.sha3_256(b"QSF2-block" + b.to_bytes(2, "big") + blk.tobytes()).digest()[:4]
            digests.append(d)
    return digests


def block_payload_bits_masked(img: np.ndarray, site_mask: np.ndarray) -> np.ndarray:
    """Return (256, 33) uint8 bits: 32-bit sub-digest + 1 global-digest bit over M(I, S)."""
    g_digest = global_digest_masked(img, site_mask)
    g_bits = np.unpackbits(np.frombuffer(g_digest, dtype=np.uint8), bitorder="big")
    b_digests = block_digests_masked(img, site_mask)

    out = np.zeros((N_BLOCKS, PAYLOAD_BITS_PER_BLOCK), dtype=np.uint8)
    for b in range(N_BLOCKS):
        out[b, :SUBDIGEST_BITS] = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        out[b, SUBDIGEST_BITS] = g_bits[b]
    return out


def sites_A() -> list[list[int]]:
    """Return the 108 public embedding site offsets per block for Variant A."""
    out: list[list[int]] = []
    for b in range(N_BLOCKS):
        perm = keyed_permutation(PUBLIC_LAYOUT_KEY, b"A" + b.to_bytes(2, "big"), BLOCK_PIXELS)
        out.append(perm[:A_SITES_PER_BLOCK])
    return out


def sites_B_credential() -> list[list[int]]:
    """Return the 100 public credential site offsets per block for Variant B."""
    out: list[list[int]] = []
    for b in range(N_BLOCKS):
        perm = keyed_permutation(PUBLIC_LAYOUT_KEY, b"B" + b.to_bytes(2, "big"), BLOCK_PIXELS)
        out.append(perm[:B_CRED_SITES_PER_BLOCK])
    return out


def sites_B_payload(K: bytes, cred_sites: list[list[int]] | None = None) -> list[list[int]]:
    """Return the 33 KEM-keyed payload site offsets per block for Variant B, disjoint from cred_sites."""
    creds = sites_B_credential() if cred_sites is None else cred_sites
    out: list[list[int]] = []
    for b in range(N_BLOCKS):
        cred_set = set(creds[b])
        perm = keyed_permutation(K, b"perm" + b.to_bytes(2, "big"), BLOCK_PIXELS)
        filtered = [p for p in perm if p not in cred_set][:B_PAYLOAD_SITES_PER_BLOCK]
        assert len(filtered) == B_PAYLOAD_SITES_PER_BLOCK
        assert cred_set.isdisjoint(filtered), f"Credential and payload sites overlap in block {b}"
        out.append(filtered)
    return out


def _write_site_bits(img: np.ndarray, per_block_sites: list[list[int]], bits_flat: np.ndarray) -> np.ndarray:
    out = img.copy()
    idx = 0
    for b, sites in enumerate(per_block_sites):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        for s in sites:
            r, c = divmod(int(s), BLOCK)
            bit = int(bits_flat[idx]) & 1
            out[y0 + r, x0 + c] = np.uint8((int(out[y0 + r, x0 + c]) & 0xFE) | bit)
            idx += 1
    assert idx == bits_flat.size
    return out


def _read_site_bits(img: np.ndarray, per_block_sites: list[list[int]]) -> np.ndarray:
    total = sum(len(s) for s in per_block_sites)
    bits = np.zeros(total, dtype=np.uint8)
    idx = 0
    for b, sites in enumerate(per_block_sites):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        for s in sites:
            r, c = divmod(int(s), BLOCK)
            bits[idx] = np.uint8(int(img[y0 + r, x0 + c]) & 1)
            idx += 1
    return bits


def _msg_A(table_bytes: bytes) -> bytes:
    return (
        b"QSF2-A-v1"
        + IMG.to_bytes(2, "big")
        + IMG.to_bytes(2, "big")
        + hashlib.sha3_256(table_bytes).digest()
    )


def _msg_B(global_d: bytes, ct: bytes) -> bytes:
    return (
        b"QSF2-B-v1"
        + IMG.to_bytes(2, "big")
        + IMG.to_bytes(2, "big")
        + global_d
        + hashlib.sha3_256(ct).digest()
    )


def embed_A(img: np.ndarray, sig_sk: bytes, seed: int) -> dict[str, Any]:
    """Embed Variant A (public, no KEM) watermark into 256x256 uint8 grayscale image."""
    src = _validate_image(img)
    sign_seed = _derive_subseed(seed, b"A-sign")
    s_a = sites_A()
    site_mask = _sites_to_mask(s_a)

    b_digests = block_digests_masked(src, site_mask)
    table_bytes = b"".join(b_digests)
    assert len(table_bytes) == A_TABLE_BYTES

    msg = _msg_A(table_bytes)
    sig = sig_sign(sig_sk, msg, seed=sign_seed)
    assert len(sig) == SIG_BYTES

    stream_bytes = _encode_framing(VARIANT_A_ID) + table_bytes + sig
    assert len(stream_bytes) == A_STREAM_BYTES
    stream_bits = np.unpackbits(np.frombuffer(stream_bytes, dtype=np.uint8), bitorder="big")
    padded_bits = np.zeros(A_TOTAL_SITES, dtype=np.uint8)
    padded_bits[:A_STREAM_BITS] = stream_bits

    watermarked = _write_site_bits(src, s_a, padded_bits)
    assert np.array_equal(watermarked >> 1, src >> 1)

    return {
        "variant": "A",
        "watermarked": watermarked,
        "info": {
            "bits_used": A_STREAM_BITS,
            "sites_total": A_TOTAL_SITES,
            "sites_per_block": A_SITES_PER_BLOCK,
            "fraction_pixels_carrying_data": float(A_STREAM_BITS / src.size),
            "fraction_pixels_sites": float(A_TOTAL_SITES / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
            "table_sha3_256": hashlib.sha3_256(table_bytes).hexdigest(),
        },
    }


def verify_A(img: np.ndarray, sig_pk: bytes) -> dict[str, Any]:
    """Verify Variant A watermarked image using only issuer ML-DSA public key."""
    rx = _validate_image(img)
    s_a = sites_A()
    site_mask = _sites_to_mask(s_a)

    raw_bits = _read_site_bits(rx, s_a)
    stream_bytes = np.packbits(raw_bits[:A_STREAM_BITS], bitorder="big").tobytes()
    pad_bits = raw_bits[A_STREAM_BITS:]

    framing_bytes = stream_bytes[:FRAMING_BYTES]
    table_bytes = stream_bytes[FRAMING_BYTES : FRAMING_BYTES + A_TABLE_BYTES]
    sig_bytes = stream_bytes[FRAMING_BYTES + A_TABLE_BYTES : A_STREAM_BYTES]

    framing_ok, framing_detail = _parse_framing(framing_bytes, VARIANT_A_ID)
    sig_valid = sig_verify(sig_pk, _msg_A(table_bytes), sig_bytes)

    recomputed = block_digests_masked(rx, site_mask)
    mismatch_counts = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.int32)
    tamper_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
    flagged_blocks: list[int] = []

    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        rec_bits = np.unpackbits(
            np.frombuffer(table_bytes[4 * b : 4 * (b + 1)], dtype=np.uint8), bitorder="big"
        )
        recomp_bits = np.unpackbits(np.frombuffer(recomputed[b], dtype=np.uint8), bitorder="big")
        mismatches = int(np.sum(rec_bits != recomp_bits))
        mismatch_counts[by, bx] = mismatches
        if mismatches > 0:
            tamper_map[by, bx] = True
            flagged_blocks.append(b)

    tamper_score = mismatch_counts.astype(np.float64) / float(SUBDIGEST_BITS)
    n_flagged = len(flagged_blocks)
    authentic_strict = bool(sig_valid and framing_ok and n_flagged == 0)

    return {
        "variant": "A",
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


def embed_B(img: np.ndarray, kem_ek: bytes, sig_sk: bytes, seed: int) -> dict[str, Any]:
    """Embed Variant B (designated verifier, KEM-keyed) watermark into 256x256 uint8 image."""
    src = _validate_image(img)
    kem_seed = _derive_subseed(seed, b"B-kem")
    sign_seed = _derive_subseed(seed, b"B-sign")

    ct, K = kem_encaps(kem_ek, seed=kem_seed)
    assert len(ct) == CT_BYTES

    cred_sites = sites_B_credential()
    pay_sites = sites_B_payload(K, cred_sites)
    combined_sites = [cred_sites[b] + pay_sites[b] for b in range(N_BLOCKS)]
    site_mask = _sites_to_mask(combined_sites)

    global_d = global_digest_masked(src, site_mask)
    payload_bits = block_payload_bits_masked(src, site_mask)
    cipher_bits = encrypt_payload(payload_bits, K)

    msg = _msg_B(global_d, ct)
    sig = sig_sign(sig_sk, msg, seed=sign_seed)
    assert len(sig) == SIG_BYTES

    cred_bytes = _encode_framing(VARIANT_B_ID) + ct + sig
    assert len(cred_bytes) == B_STREAM_BYTES
    cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
    cred_padded = np.zeros(B_TOTAL_CRED_SITES, dtype=np.uint8)
    cred_padded[:B_STREAM_BITS] = cred_bits

    watermarked = _write_site_bits(src, cred_sites, cred_padded)
    watermarked = _write_site_bits(watermarked, pay_sites, cipher_bits.reshape(-1))
    assert np.array_equal(watermarked >> 1, src >> 1)

    bits_used = B_STREAM_BITS + int(cipher_bits.size)
    sites_total = B_TOTAL_CRED_SITES + int(cipher_bits.size)
    return {
        "variant": "B",
        "watermarked": watermarked,
        "ct": ct,
        "info": {
            "bits_used": bits_used,
            "credential_bits_used": B_STREAM_BITS,
            "payload_bits_used": int(cipher_bits.size),
            "sites_total": sites_total,
            "sites_per_block": B_TOTAL_SITES_PER_BLOCK,
            "fraction_pixels_carrying_data": float(bits_used / src.size),
            "fraction_pixels_sites": float(sites_total / src.size),
            "pixels_changed": int(np.sum(watermarked != src)),
            "global_digest_hex": global_d.hex(),
        },
    }


def verify_B(img: np.ndarray, kem_dk: bytes, sig_pk: bytes) -> dict[str, Any]:
    """Verify Variant B watermarked image using kem_dk and issuer sig_pk. Never raises on tampered images."""
    rx = _validate_image(img)
    cred_sites = sites_B_credential()

    cred_raw_bits = _read_site_bits(rx, cred_sites)
    cred_stream_bytes = np.packbits(cred_raw_bits[:B_STREAM_BITS], bitorder="big").tobytes()
    pad_bits = cred_raw_bits[B_STREAM_BITS:]

    framing_bytes = cred_stream_bytes[:FRAMING_BYTES]
    ct_bytes = cred_stream_bytes[FRAMING_BYTES : FRAMING_BYTES + CT_BYTES]
    sig_bytes = cred_stream_bytes[FRAMING_BYTES + CT_BYTES : B_STREAM_BYTES]

    framing_ok, framing_detail = _parse_framing(framing_bytes, VARIANT_B_ID)

    decaps_ok = True
    decaps_error: str | None = None
    try:
        K = kem_decaps(kem_dk, ct_bytes)
        pay_sites = sites_B_payload(K, cred_sites)
    except Exception as exc:
        decaps_ok = False
        decaps_error = str(exc)
        K = b""
        pay_sites = []

    if not decaps_ok:
        all_blocks = list(range(N_BLOCKS))
        tamper_map = np.ones((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
        mismatch_counts = np.full((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), SUBDIGEST_BITS, dtype=np.int32)
        tamper_score = np.ones((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.float64)
        return {
            "variant": "B",
            "sig_valid": False,
            "framing_ok": bool(framing_ok),
            "framing_detail": framing_detail,
            "flagged_blocks": all_blocks,
            "n_flagged": N_BLOCKS,
            "tamper_map": tamper_map,
            "mismatch_counts": mismatch_counts,
            "tamper_score": tamper_score,
            "authentic_global": False,
            "dbit_mismatch_total": N_BLOCKS,
            "authentic_strict": False,
            "corrupted_info": {
                "framing_ok": bool(framing_ok),
                "decaps_ok": False,
                "decaps_error": decaps_error,
                "sig_valid": False,
                "pad_nonzero_bits": int(np.sum(pad_bits != 0)),
                "mismatched_subdigest_blocks": all_blocks,
                "dbit_mismatched_blocks": all_blocks,
            },
        }

    combined_sites = [cred_sites[b] + pay_sites[b] for b in range(N_BLOCKS)]
    site_mask = _sites_to_mask(combined_sites)

    d_recomp = global_digest_masked(rx, site_mask)
    recomputed_payload = block_payload_bits_masked(rx, site_mask)

    sig_valid = sig_verify(sig_pk, _msg_B(d_recomp, ct_bytes), sig_bytes)

    pay_raw_bits = _read_site_bits(rx, pay_sites).reshape((N_BLOCKS, B_PAYLOAD_SITES_PER_BLOCK))
    recovered_payload = decrypt_payload(pay_raw_bits, K)

    mismatch_counts = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.int32)
    tamper_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
    flagged_blocks: list[int] = []
    dbit_mismatched_blocks: list[int] = []

    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        mismatches = int(np.sum(recovered_payload[b, :SUBDIGEST_BITS] != recomputed_payload[b, :SUBDIGEST_BITS]))
        mismatch_counts[by, bx] = mismatches
        if mismatches > 0:
            tamper_map[by, bx] = True
            flagged_blocks.append(b)
        if int(recovered_payload[b, SUBDIGEST_BITS]) != int(recomputed_payload[b, SUBDIGEST_BITS]):
            dbit_mismatched_blocks.append(b)

    d_recov = np.packbits(recovered_payload[:, SUBDIGEST_BITS], bitorder="big").tobytes()
    authentic_global = bool(d_recov == d_recomp)
    dbit_mismatch_total = len(dbit_mismatched_blocks)
    tamper_score = mismatch_counts.astype(np.float64) / float(SUBDIGEST_BITS)
    n_flagged = len(flagged_blocks)
    authentic_strict = bool(sig_valid and framing_ok and authentic_global and n_flagged == 0)

    return {
        "variant": "B",
        "sig_valid": bool(sig_valid),
        "framing_ok": bool(framing_ok),
        "framing_detail": framing_detail,
        "flagged_blocks": flagged_blocks,
        "n_flagged": int(n_flagged),
        "tamper_map": tamper_map,
        "mismatch_counts": mismatch_counts,
        "tamper_score": tamper_score,
        "authentic_global": authentic_global,
        "dbit_mismatch_total": int(dbit_mismatch_total),
        "authentic_strict": authentic_strict,
        "corrupted_info": {
            "framing_ok": bool(framing_ok),
            "decaps_ok": True,
            "sig_valid": bool(sig_valid),
            "pad_nonzero_bits": int(np.sum(pad_bits != 0)),
            "mismatched_subdigest_blocks": flagged_blocks,
            "dbit_mismatched_blocks": dbit_mismatched_blocks,
        },
    }

