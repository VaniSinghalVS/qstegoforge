"""Tests for qsf2.scheme (Phase 2)."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.crypto import BLOCK, IMG, N_BLOCKS, block_sites, global_digest, kem_decaps, kem_keygen
from qsf2.scheme import embed, verify


def _load_gray(rel_path: str) -> np.ndarray:
    with Image.open(REPO_ROOT / rel_path) as im:
        return np.asarray(im, dtype=np.uint8)


def _load_benchmark_images() -> list[tuple[str, np.ndarray]]:
    celeba001 = _load_gray("datasets/celeba/001.png")
    coco001 = _load_gray("datasets/coco/001.png")
    doc001 = _load_gray("datasets/documents/001.png")
    synth = np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    return [
        ("celeba/001.png", celeba001),
        ("coco/001.png", coco001),
        ("documents/001.png", doc001),
        ("synthetic_rng777", synth),
    ]


def _gt_upper_plane_changed_blocks(wm: np.ndarray, attacked: np.ndarray) -> set[tuple[int, int]]:
    gt = set()
    for by in range(16):
        for bx in range(16):
            y0, y1 = by * BLOCK, (by + 1) * BLOCK
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            if not np.array_equal(wm[y0:y1, x0:x1] >> 1, attacked[y0:y1, x0:x1] >> 1):
                gt.add((by, bx))
    return gt


def _flagged_blocks_set(tamper_map: np.ndarray) -> set[tuple[int, int]]:
    ys, xs = np.where(tamper_map)
    return {(int(y), int(x)) for y, x in zip(ys, xs)}


def test_verify_signature_has_no_pk():
    params = list(inspect.signature(verify).parameters.keys())
    assert "pk" not in params
    assert params == ["img", "dk", "ct", "mode"]


def test_image_validation_no_resize_or_pad():
    ek, dk = kem_keygen(seed=91)
    ct, _ = embed(np.zeros((IMG, IMG), dtype=np.uint8), ek, seed=92).ct, None
    for bad in [
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((128, 256), dtype=np.uint8),
        np.zeros((IMG, IMG, 3), dtype=np.uint8),
    ]:
        with pytest.raises(ValueError):
            embed(bad, ek, seed=92)
        with pytest.raises(ValueError):
            verify(bad, dk, ct)

    for bad_dtype in [
        np.zeros((IMG, IMG), dtype=np.float32),
        np.zeros((IMG, IMG), dtype=np.int32),
    ]:
        with pytest.raises(TypeError):
            embed(bad_dtype, ek, seed=92)
        with pytest.raises(TypeError):
            verify(bad_dtype, dk, ct)


def test_substitution_semantics_and_non_site_untouched():
    img = np.random.default_rng(101).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    ek, dk = kem_keygen(seed=102)
    res = embed(img, ek, seed=103, mode="classical")

    assert np.array_equal(res.watermarked >> 1, img >> 1)
    assert res.info["payload_bits_total"] == 256 * 33
    assert res.info["fraction_pixels_used"] == (256 * 33) / (256 * 256)

    K = kem_decaps(dk, res.ct)
    site_mask = np.zeros((IMG, IMG), dtype=bool)
    for by in range(16):
        for bx in range(16):
            b = by * 16 + bx
            for off in block_sites(K, b):
                r, c = divmod(off, BLOCK)
                site_mask[by * BLOCK + r, bx * BLOCK + c] = True

    assert int(np.sum(site_mask)) == 8448
    assert np.array_equal(res.watermarked[~site_mask], img[~site_mask])


def test_clean_roundtrip_all_4_images_classical():
    ek, dk = kem_keygen(seed=200)
    psnr_min_bound = 10.0 * math.log10(255.0 ** 2)

    for idx, (name, img) in enumerate(_load_benchmark_images()):
        res = embed(img, ek, seed=210 + idx, mode="classical")
        ver = verify(res.watermarked, dk, res.ct, mode="classical")
        assert ver.authentic_global is True, name
        assert ver.authentic_strict is True, name
        assert ver.n_flagged == 0, name
        assert ver.dbit_mismatch_total == 0, name

        max_diff = int(np.max(np.abs(res.watermarked.astype(np.int16) - img.astype(np.int16))))
        assert max_diff <= 1
        p_val = float(psnr(img, res.watermarked, data_range=255))
        s_val = float(ssim(img, res.watermarked, data_range=255))
        assert p_val >= psnr_min_bound
        assert s_val > 0.99


def test_seeded_determinism_and_reembed_digest():
    img = _load_gray("datasets/celeba/001.png")
    ek, _ = kem_keygen(seed=300)

    r1 = embed(img, ek, seed=301, mode="classical")
    r2 = embed(img, ek, seed=301, mode="classical")
    assert np.array_equal(r1.watermarked, r2.watermarked)
    assert r1.ct == r2.ct

    r_re = embed(r1.watermarked, ek, seed=302, mode="classical")
    assert global_digest(r_re.watermarked) == global_digest(img)


def test_wrong_dk_fails_verification():
    img = _load_gray("datasets/coco/001.png")
    ek, _ = kem_keygen(seed=400)
    _, dk_wrong = kem_keygen(seed=401)

    res = embed(img, ek, seed=402, mode="classical")
    ver = verify(res.watermarked, dk_wrong, res.ct, mode="classical")
    assert ver.authentic_global is False
    assert ver.authentic_strict is False
    assert ver.n_flagged > 0


def test_tamper_smoke_aligned_and_straddling_blackouts():
    # Use a real image not in the 4-image benchmark
    img = _load_gray("datasets/celeba/002.png")
    ek, dk = kem_keygen(seed=500)
    res = embed(img, ek, seed=501, mode="classical")

    # 1. Block-aligned 32x32 blackout: y=32:64, x=48:80 -> blocks (2..3, 3..4)
    atk_aligned = res.watermarked.copy()
    atk_aligned[32:64, 48:80] = 0
    gt_aligned = _gt_upper_plane_changed_blocks(res.watermarked, atk_aligned)
    ver_aligned = verify(atk_aligned, dk, res.ct, mode="classical")
    flagged_aligned = _flagged_blocks_set(ver_aligned.tamper_map)
    assert ver_aligned.authentic_global is False
    assert ver_aligned.authentic_strict is False
    assert flagged_aligned == gt_aligned
    assert ver_aligned.dbit_mismatch_total > 0

    # 2. Straddling 16x16 blackout: y=40:56, x=40:56 -> straddles 4 blocks (2..3, 2..3)
    atk_straddle = res.watermarked.copy()
    atk_straddle[40:56, 40:56] = 0
    gt_straddle = _gt_upper_plane_changed_blocks(res.watermarked, atk_straddle)
    ver_straddle = verify(atk_straddle, dk, res.ct, mode="classical")
    flagged_straddle = _flagged_blocks_set(ver_straddle.tamper_map)
    assert ver_straddle.authentic_global is False
    assert ver_straddle.authentic_strict is False
    assert flagged_straddle == gt_straddle
    assert ver_straddle.dbit_mismatch_total > 0


def test_documented_lsb_limitations():
    img = _load_gray("datasets/celeba/002.png")
    ek, dk = kem_keygen(seed=600)
    res = embed(img, ek, seed=601, mode="classical")
    K = kem_decaps(dk, res.ct)

    sites_b0 = block_sites(K, 0)
    non_site_off = next(off for off in range(256) if off not in set(sites_b0))
    sub_site_off = sites_b0[0]  # payload index 0 (< 32, sub-digest bit)
    dbit_site_off = sites_b0[32]  # payload index 32 (global D-bit)

    # 1. Flip bit 0 at a non-site pixel -> stays fully authentic
    wm_non_site = res.watermarked.copy()
    wm_non_site[non_site_off // 16, non_site_off % 16] ^= np.uint8(0x01)
    ver_non_site = verify(wm_non_site, dk, res.ct, mode="classical")
    assert ver_non_site.authentic_global is True
    assert ver_non_site.authentic_strict is True
    assert ver_non_site.n_flagged == 0
    assert ver_non_site.dbit_mismatch_total == 0

    # 2. Flip bit 0 at a sub-digest site in block 0 -> authentic_global=True, only block (0,0) flagged
    wm_sub = res.watermarked.copy()
    wm_sub[sub_site_off // 16, sub_site_off % 16] ^= np.uint8(0x01)
    ver_sub = verify(wm_sub, dk, res.ct, mode="classical")
    assert ver_sub.authentic_global is True
    assert ver_sub.authentic_strict is False
    assert ver_sub.n_flagged == 1
    assert _flagged_blocks_set(ver_sub.tamper_map) == {(0, 0)}
    assert ver_sub.dbit_mismatch_total == 0

    # 3. Flip bit 0 at the D-bit site in block 0 -> authentic_global=False, n_flagged=0, dbit_mismatch_total=1
    wm_dbit = res.watermarked.copy()
    wm_dbit[dbit_site_off // 16, dbit_site_off % 16] ^= np.uint8(0x01)
    ver_dbit = verify(wm_dbit, dk, res.ct, mode="classical")
    assert ver_dbit.authentic_global is False
    assert ver_dbit.authentic_strict is False
    assert ver_dbit.n_flagged == 0
    assert ver_dbit.dbit_mismatch_total == 1


def test_tamper_suite_exact_equality_three_images():
    ek, dk = kem_keygen(seed=700)
    for idx, rel in enumerate(["datasets/celeba/001.png", "datasets/coco/001.png", "datasets/documents/001.png"]):
        img = _load_gray(rel)
        res = embed(img, ek, seed=710 + idx, mode="classical")
        rng = np.random.default_rng(720 + idx)

        r8_y = int(rng.integers(0, IMG - 8 + 1))
        r8_x = int(rng.integers(0, IMG - 8 + 1))
        r24_y = int(rng.integers(0, IMG - 24 + 1))
        r24_x = int(rng.integers(0, IMG - 24 + 1))
        px_y = int(rng.integers(0, IMG))
        px_x = int(rng.integers(0, IMG))

        cases = []
        a1 = res.watermarked.copy(); a1[32:64, 48:80] = 0; cases.append(("aligned_32x32", a1))
        a2 = res.watermarked.copy(); a2[40:56, 40:56] = 0; cases.append(("straddle_16x16", a2))
        a3 = res.watermarked.copy(); a3[r8_y:r8_y+8, r8_x:r8_x+8] = 0; cases.append(("random_8x8", a3))
        a4 = res.watermarked.copy(); a4[r24_y:r24_y+24, r24_x:r24_x+24] = 0; cases.append(("random_24x24", a4))
        a5 = res.watermarked.copy(); a5[64:128, 64:128] = 0; cases.append(("blackout_64x64", a5))
        a6 = res.watermarked.copy(); a6[px_y, px_x] ^= np.uint8(1 << 3); cases.append(("single_pixel_bit3", a6))
        a7 = res.watermarked.copy(); a7[160:192, 160:192] = res.watermarked[16:48, 16:48]; cases.append(("copy_move_32x32", a7))

        for cname, atk in cases:
            gt = _gt_upper_plane_changed_blocks(res.watermarked, atk)
            if not gt:
                continue
            ver = verify(atk, dk, res.ct, mode="classical")
            flg = _flagged_blocks_set(ver.tamper_map)
            assert flg == gt, f"{rel} {cname}: flagged={flg} != gt={gt}"
