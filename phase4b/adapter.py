"""Adapter wrapping qsf2.hybrid embed_A/verify_A and embed_B/verify_B
to match the Phase 3a.1 harness interface without modifying qsf2/hybrid.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from qsf2.hybrid import (
    embed_A,
    embed_B,
    verify_A,
    verify_B,
)


@dataclass(frozen=True)
class HybridEmbedResult:
    variant: str
    watermarked: np.ndarray
    ct: bytes | None
    info: dict[str, Any]


@dataclass(frozen=True)
class HybridVerifyResult:
    variant: str
    authentic_global: bool
    authentic_strict: bool
    tamper_map: np.ndarray
    mismatch_counts: np.ndarray
    tamper_score: np.ndarray
    n_flagged: int
    dbit_mismatch_total: int
    sig_valid: bool
    framing_ok: bool
    flagged_blocks: list[int]
    corrupted_info: dict[str, Any]


def embed_variant(
    variant: str,
    img: np.ndarray,
    *,
    ek: bytes | None = None,
    sk: bytes,
    seed: int,
) -> HybridEmbedResult:
    if variant == "A":
        res = embed_A(img, sk, seed=seed)
        return HybridEmbedResult(
            variant="A",
            watermarked=res["watermarked"],
            ct=None,
            info=res["info"],
        )
    if variant == "B":
        if ek is None:
            raise ValueError("ek is required for Variant B")
        res = embed_B(img, ek, sk, seed=seed)
        return HybridEmbedResult(
            variant="B",
            watermarked=res["watermarked"],
            ct=res["ct"],
            info=res["info"],
        )
    raise ValueError(f"Unknown variant: {variant!r}")


def verify_variant(
    variant: str,
    img: np.ndarray,
    *,
    dk: bytes | None = None,
    pk: bytes,
) -> HybridVerifyResult:
    if variant == "A":
        res = verify_A(img, pk)
        return HybridVerifyResult(
            variant="A",
            authentic_global=bool(res["authentic_strict"]),
            authentic_strict=bool(res["authentic_strict"]),
            tamper_map=res["tamper_map"],
            mismatch_counts=res["mismatch_counts"],
            tamper_score=res["tamper_score"],
            n_flagged=int(res["n_flagged"]),
            dbit_mismatch_total=0,
            sig_valid=bool(res["sig_valid"]),
            framing_ok=bool(res["framing_ok"]),
            flagged_blocks=list(res["flagged_blocks"]),
            corrupted_info=dict(res["corrupted_info"]),
        )
    if variant == "B":
        if dk is None:
            raise ValueError("dk is required for Variant B")
        res = verify_B(img, dk, pk)
        return HybridVerifyResult(
            variant="B",
            authentic_global=bool(res["authentic_global"]),
            authentic_strict=bool(res["authentic_strict"]),
            tamper_map=res["tamper_map"],
            mismatch_counts=res["mismatch_counts"],
            tamper_score=res["tamper_score"],
            n_flagged=int(res["n_flagged"]),
            dbit_mismatch_total=int(res["dbit_mismatch_total"]),
            sig_valid=bool(res["sig_valid"]),
            framing_ok=bool(res["framing_ok"]),
            flagged_blocks=list(res["flagged_blocks"]),
            corrupted_info=dict(res["corrupted_info"]),
        )
    raise ValueError(f"Unknown variant: {variant!r}")

