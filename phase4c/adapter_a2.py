"""Adapter wrapping embed_A2 / verify_A2 alongside Phase 4b's embed_variant / verify_variant."""

from __future__ import annotations

import numpy as np

from phase4b.adapter import HybridEmbedResult, HybridVerifyResult, embed_variant, verify_variant
from qsf2.hybrid_a2 import embed_A2, verify_A2


def embed_any(
    variant: str,
    img: np.ndarray,
    *,
    ek: bytes | None = None,
    sk: bytes,
    seed: int,
) -> HybridEmbedResult:
    if variant == "A2":
        res = embed_A2(img, sk, seed=seed)
        return HybridEmbedResult(
            variant="A2",
            watermarked=res["watermarked"],
            ct=None,
            info=res["info"],
        )
    return embed_variant(variant, img, ek=ek, sk=sk, seed=seed)


def verify_any(
    variant: str,
    img: np.ndarray,
    *,
    dk: bytes | None = None,
    pk: bytes,
) -> HybridVerifyResult:
    if variant == "A2":
        res = verify_A2(img, pk)
        return HybridVerifyResult(
            variant="A2",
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
    return verify_variant(variant, img, dk=dk, pk=pk)

