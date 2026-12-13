"""QStegoForge v2 embedding and verification scheme (classical and quantum NEQR modes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    PAYLOAD_BITS_PER_BLOCK,
    SUBDIGEST_BITS,
    block_payload_bits,
    block_sites,
    decrypt_payload,
    encrypt_payload,
    global_digest,
    kem_decaps,
    kem_encaps,
)

BLOCKS_PER_SIDE = IMG // BLOCK  # 16x16 grid of 16x16 blocks, row-major


@dataclass(frozen=True)
class EmbedResult:
    """Output of qsf2.scheme.embed."""

    watermarked: np.ndarray
    ct: bytes
    info: dict[str, Any]


@dataclass(frozen=True)
class VerifyResult:
    """Output of qsf2.scheme.verify."""

    authentic_global: bool
    authentic_strict: bool
    tamper_map: np.ndarray
    mismatch_counts: np.ndarray
    tamper_score: np.ndarray
    D_recovered_hex: str
    D_recomputed_hex: str
    n_flagged: int
    dbit_mismatch_map: np.ndarray
    dbit_mismatch_total: int
    quantum_block_stats: list[dict[str, Any]] | None = None

    def fields_equal(self, other: "VerifyResult") -> bool:
        """Compare all verification fields (ignoring optional timing metadata)."""
        return (
            self.authentic_global == other.authentic_global
            and self.authentic_strict == other.authentic_strict
            and np.array_equal(self.tamper_map, other.tamper_map)
            and np.array_equal(self.mismatch_counts, other.mismatch_counts)
            and np.allclose(self.tamper_score, other.tamper_score, rtol=0.0, atol=0.0)
            and self.D_recovered_hex == other.D_recovered_hex
            and self.D_recomputed_hex == other.D_recomputed_hex
            and self.n_flagged == other.n_flagged
            and np.array_equal(self.dbit_mismatch_map, other.dbit_mismatch_map)
            and self.dbit_mismatch_total == other.dbit_mismatch_total
        )


def validate_image(img: np.ndarray) -> np.ndarray:
    """Validate that img is an exact (256, 256) uint8 grayscale array (no resizing/padding)."""
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.shape != (IMG, IMG):
        raise ValueError(
            f"Image must be exact {IMG}x{IMG} 2D grayscale (no resizing or padding), got shape {arr.shape}"
        )
    if arr.dtype != np.uint8:
        raise TypeError(f"Image dtype must be uint8, got {arr.dtype}")
    return arr


def _validate_mode(mode: str) -> str:
    if mode not in ("classical", "quantum"):
        raise ValueError(f"mode must be 'classical' or 'quantum', got {mode!r}")
    return mode


def describe_block_layout() -> dict[str, Any]:
    """Return the 16x16 row-major block layout matching qsf2.crypto."""
    return {
        "img_size": IMG,
        "block_size": BLOCK,
        "grid_shape": [BLOCKS_PER_SIDE, BLOCKS_PER_SIDE],
        "n_blocks": N_BLOCKS,
        "order": "row-major (b = by * 16 + bx)",
        "site_mapping": "row = s // 16, col = s % 16 for s in 0..255",
    }


def embed(
    img: np.ndarray,
    ek: bytes,
    seed: int | None = None,
    mode: str = "classical",
) -> EmbedResult:
    """Embed encrypted tamper-localization digests into bit-plane 0 at keyed sites.

    Uses substitution (setting site LSB equal to ciphertext bit) rather than XOR.
    Non-site pixels and bit planes 1..7 are left untouched.
    """
    src = validate_image(img)
    _validate_mode(mode)

    ct, K = kem_encaps(ek, seed=seed)
    payload_bits = block_payload_bits(src)
    cipher_bits = encrypt_payload(payload_bits, K)

    watermarked = src.copy()
    quantum_stats: list[dict[str, Any]] | None = None
    if mode == "quantum":
        from qsf2.quantum import embed_block_neqr

        quantum_stats = []

    for by in range(BLOCKS_PER_SIDE):
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        for bx in range(BLOCKS_PER_SIDE):
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            b = by * BLOCKS_PER_SIDE + bx
            sites = block_sites(K, b)
            target_bits = cipher_bits[b]

            if mode == "classical":
                blk = watermarked[y0:y1, x0:x1]
                for idx, site in enumerate(sites):
                    r, c = divmod(int(site), BLOCK)
                    bit = int(target_bits[idx]) & 1
                    blk[r, c] = np.uint8((int(blk[r, c]) & 0xFE) | bit)
            else:
                blk_in = src[y0:y1, x0:x1]
                blk_wm, stats = embed_block_neqr(blk_in, sites, target_bits, block_index=b)
                watermarked[y0:y1, x0:x1] = blk_wm
                assert quantum_stats is not None
                quantum_stats.append(stats.to_dict())

    assert np.array_equal(watermarked >> 1, src >> 1), "Upper 7 bit planes were altered during embedding"

    payload_bits_total = int(cipher_bits.size)
    pixels_changed = int(np.sum(watermarked != src))
    info: dict[str, Any] = {
        "mode": mode,
        "block_layout": describe_block_layout(),
        "payload_bits_total": payload_bits_total,
        "fraction_pixels_used": float(payload_bits_total / src.size),
        "pixels_changed": pixels_changed,
    }
    if quantum_stats is not None:
        info["quantum_block_stats"] = quantum_stats

    return EmbedResult(watermarked=watermarked, ct=ct, info=info)


def verify(
    img: np.ndarray,
    dk: bytes,
    ct: bytes,
    mode: str = "classical",
) -> VerifyResult:
    """Verify and tamper-localize an image using only dk and ct (no pk)."""
    rx = validate_image(img)
    _validate_mode(mode)

    quantum_stats: list[dict[str, Any]] | None = None
    if mode == "quantum":
        from qsf2.quantum import roundtrip_block_neqr

        decoded_img = np.zeros_like(rx)
        quantum_stats = []
        for by in range(BLOCKS_PER_SIDE):
            y0, y1 = by * BLOCK, (by + 1) * BLOCK
            for bx in range(BLOCKS_PER_SIDE):
                x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
                b = by * BLOCKS_PER_SIDE + bx
                blk_dec, stats = roundtrip_block_neqr(rx[y0:y1, x0:x1], block_index=b)
                decoded_img[y0:y1, x0:x1] = blk_dec
                quantum_stats.append(stats.to_dict())
    else:
        decoded_img = rx

    K = kem_decaps(dk, ct)
    extracted_cipher = np.zeros((N_BLOCKS, PAYLOAD_BITS_PER_BLOCK), dtype=np.uint8)
    for by in range(BLOCKS_PER_SIDE):
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        for bx in range(BLOCKS_PER_SIDE):
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            b = by * BLOCKS_PER_SIDE + bx
            blk = decoded_img[y0:y1, x0:x1]
            sites = block_sites(K, b)
            for idx, site in enumerate(sites):
                r, c = divmod(int(site), BLOCK)
                extracted_cipher[b, idx] = np.uint8(int(blk[r, c]) & 1)

    recovered_bits = decrypt_payload(extracted_cipher, K)
    recomputed_bits = block_payload_bits(decoded_img)
    D_recomputed = global_digest(decoded_img)
    D_recovered = np.packbits(recovered_bits[:, 32], bitorder="big").tobytes()

    mismatch_counts = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=np.int64)
    tamper_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
    dbit_mismatch_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)

    for by in range(BLOCKS_PER_SIDE):
        for bx in range(BLOCKS_PER_SIDE):
            b = by * BLOCKS_PER_SIDE + bx
            sub_mismatches = int(
                np.sum(recovered_bits[b, :SUBDIGEST_BITS] != recomputed_bits[b, :SUBDIGEST_BITS])
            )
            mismatch_counts[by, bx] = sub_mismatches
            tamper_map[by, bx] = sub_mismatches > 0
            dbit_mismatch_map[by, bx] = bool(recovered_bits[b, SUBDIGEST_BITS] != recomputed_bits[b, SUBDIGEST_BITS])

    tamper_score = mismatch_counts.astype(np.float64) / float(SUBDIGEST_BITS)
    n_flagged = int(np.sum(tamper_map))
    dbit_mismatch_total = int(np.sum(dbit_mismatch_map))
    authentic_global = D_recovered == D_recomputed
    authentic_strict = bool(authentic_global and (n_flagged == 0))

    return VerifyResult(
        authentic_global=authentic_global,
        authentic_strict=authentic_strict,
        tamper_map=tamper_map,
        mismatch_counts=mismatch_counts,
        tamper_score=tamper_score,
        D_recovered_hex=D_recovered.hex(),
        D_recomputed_hex=D_recomputed.hex(),
        n_flagged=n_flagged,
        dbit_mismatch_map=dbit_mismatch_map,
        dbit_mismatch_total=dbit_mismatch_total,
        quantum_block_stats=quantum_stats,
    )

