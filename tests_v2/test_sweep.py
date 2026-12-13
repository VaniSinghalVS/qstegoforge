"""Tests for Phase 5b generalized A2 sweep (qsf2/sweep.py)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.crypto import IMG, sig_keygen
from qsf2.hybrid_a2 import embed_A2
from qsf2.sweep import (
    CRED_STREAM_BITS,
    block_digests_masked_s,
    embed_sweep,
    sites_to_mask_s,
    sweep_config,
    sweep_sites,
    verify_sweep,
)

S_VALUES = (8, 16, 32)
D_VALUES = (8, 16, 24, 32)


def _load_images(n: int = 5) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return [
        np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8)
        for e in manifest["entries"][:n]
    ]


def test_regression_lock_16_32_matches_embed_A2():
    imgs = _load_images(5)
    _, sk = sig_keygen(seed=7301)
    for i, img in enumerate(imgs):
        seed_i = 7310 + i
        r_a2 = embed_A2(img, sk, seed=seed_i)
        r_sw = embed_sweep(img, 16, 32, sk, seed=seed_i)
        assert np.array_equal(r_sw["watermarked"], r_a2["watermarked"])
        assert r_sw["info"]["bits_used"] == r_a2["info"]["bits_used"]
        assert r_sw["info"]["sites_total"] == r_a2["info"]["sites_total"]


def test_site_counts_and_infeasible_error():
    counts: dict[str, int] = {}
    for s in S_VALUES:
        for d in D_VALUES:
            cfg = sweep_config(s, d)
            n_blocks = (IMG // s) ** 2
            expected_c = math.ceil(CRED_STREAM_BITS / n_blocks)
            assert cfg["sites_per_block"] == d + expected_c
            assert cfg["sites_per_block"] <= s * s
            sites = sweep_sites(s, d)
            assert len(sites) == n_blocks
            assert all(len(blk) == d + expected_c and len(set(blk)) == d + expected_c for blk in sites)
            counts[f"s{s}_d{d}"] = cfg["sites_per_block"]

    with pytest.raises(ValueError, match="Infeasible configuration"):
        sweep_config(4, 32)
    with pytest.raises(ValueError, match="Infeasible configuration"):
        sweep_config(8, 64)
    print("\n[SWEEP_SITE_COUNTS]", json.dumps(counts))


def test_clean_roundtrip_and_determinism_all_12_configs():
    img = _load_images(1)[0]
    pk, sk = sig_keygen(seed=7401)
    for s in S_VALUES:
        for d in D_VALUES:
            r1 = embed_sweep(img, s, d, sk, seed=7410)
            r2 = embed_sweep(img, s, d, sk, seed=7410)
            assert np.array_equal(r1["watermarked"], r2["watermarked"])
            vr = verify_sweep(r1["watermarked"], s, d, pk)
            assert vr["authentic_strict"] is True
            assert vr["sig_valid"] is True
            assert vr["framing_ok"] is True
            assert vr["n_flagged"] == 0
            assert not np.any(vr["flagged_pixel_mask"])


def test_non_site_lsb_flips_100_all_12_configs():
    img = _load_images(1)[0]
    pk, sk = sig_keygen(seed=7501)
    rng = np.random.default_rng(7502)

    for s in S_VALUES:
        blocks_per_side = IMG // s
        for d in D_VALUES:
            wm = embed_sweep(img, s, d, sk, seed=7510)["watermarked"]
            mask = sites_to_mask_s(sweep_sites(s, d), s)
            non_sites = np.argwhere(~mask)
            orig_digests = block_digests_masked_s(wm, mask, s, d // 8)
            detected = 0
            for idx in rng.choice(len(non_sites), size=100, replace=False):
                y, x = int(non_sites[idx, 0]), int(non_sites[idx, 1])
                expected_b = (y // s) * blocks_per_side + (x // s)
                atk = wm.copy()
                atk[y, x] ^= np.uint8(1)
                vr = verify_sweep(atk, s, d, pk)
                if vr["authentic_strict"]:
                    # Must only happen for d=8 via an exact 8-bit digest collision
                    assert d == 8
                    new_d = block_digests_masked_s(atk, mask, s, 1)[expected_b]
                    assert new_d == orig_digests[expected_b]
                    continue
                detected += 1
                assert vr["flagged_blocks"] == [expected_b]

                expected_px = np.zeros((IMG, IMG), dtype=bool)
                by, bx = divmod(expected_b, blocks_per_side)
                expected_px[by * s : (by + 1) * s, bx * s : (bx + 1) * s] = True
                assert np.array_equal(vr["flagged_pixel_mask"], expected_px)
            if d >= 16:
                assert detected == 100
            else:
                assert detected >= 95


def test_own_digest_site_flips_flag_exact_own_block():
    img = _load_images(1)[0]
    pk, sk = sig_keygen(seed=7601)
    rng = np.random.default_rng(7602)

    for s in S_VALUES:
        blocks_per_side = IMG // s
        n_blocks = blocks_per_side * blocks_per_side
        for d in D_VALUES:
            wm = embed_sweep(img, s, d, sk, seed=7610)["watermarked"]
            sites = sweep_sites(s, d)
            for b in rng.choice(n_blocks, size=20, replace=False):
                j = int(rng.integers(0, d))
                by, bx = divmod(int(b), blocks_per_side)
                r, c = divmod(int(sites[int(b)][j]), s)
                atk = wm.copy()
                atk[by * s + r, bx * s + c] ^= np.uint8(1)
                vr = verify_sweep(atk, s, d, pk)
                assert vr["authentic_strict"] is False
                assert vr["flagged_blocks"] == [int(b)]
