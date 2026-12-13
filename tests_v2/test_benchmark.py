"""Tests for qsf2.attacks and qsf2.metrics (Phase 3a)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.attacks import (
    attack_blackout,
    attack_copy_move,
    attack_splice,
    attack_telea_inpaint,
    control_gaussian_noise,
    control_jpeg,
    control_lsb_noise,
    control_lsb_strip,
    control_resize_bilinear,
)
from qsf2.metrics import (
    block_ground_truth,
    classify_extra_flags,
    confusion_and_scores,
    expand_blocks_to_pixels,
    lsb_only_miss_stats,
    pixel_changed_any,
    pixel_ground_truth,
    resolution_bound_iou,
    wilson_ci,
)


def test_generators_deterministic_for_fixed_seed():
    img = np.random.default_rng(10).integers(0, 256, size=(256, 256), dtype=np.uint8)
    donor = np.random.default_rng(11).integers(0, 256, size=(256, 256), dtype=np.uint8)

    cases = [
        lambda r: attack_blackout(img, r, 32),
        lambda r: attack_copy_move(img, r, 32),
        lambda r: attack_splice(img, r, 32, donor, "donor"),
        lambda r: attack_telea_inpaint(img, r, side=32, blob=False),
        lambda r: attack_telea_inpaint(img, r, blob=True),
        lambda r: control_jpeg(img, r, 75),
        lambda r: control_gaussian_noise(img, r, 4.0),
        lambda r: control_resize_bilinear(img, r, 128),
        lambda r: control_lsb_noise(img, r, 0.1),
        lambda r: control_lsb_strip(img, r),
    ]
    for fn in cases:
        a1, p1 = fn(np.random.default_rng(999))
        a2, p2 = fn(np.random.default_rng(999))
        assert np.array_equal(a1, a2)
        assert p1 == p2


def test_ground_truth_from_actual_pixel_changes():
    wm = np.full((256, 256), 100, dtype=np.uint8)
    # Bit-0 flip only -> empty pixel GT and empty block GT
    lsb_only = wm.copy()
    lsb_only[20, 35] ^= np.uint8(0x01)
    pgt0 = pixel_ground_truth(wm, lsb_only)
    bgt0 = block_ground_truth(pgt0)
    assert int(np.sum(pgt0)) == 0
    assert int(np.sum(bgt0)) == 0

    # Bit-3 flip in block (1, 2) -> exactly 1 pixel and 1 block
    hi = wm.copy()
    hi[20, 35] ^= np.uint8(1 << 3)
    pgt1 = pixel_ground_truth(wm, hi)
    bgt1 = block_ground_truth(pgt1)
    assert int(np.sum(pgt1)) == 1
    assert bool(pgt1[20, 35]) is True
    assert int(np.sum(bgt1)) == 1
    assert bool(bgt1[1, 2]) is True


def test_confusion_and_scores_toy_cases():
    gt = np.zeros((4, 4), dtype=bool)
    gt[0, 0] = True
    gt[1, 1] = True

    # Perfect
    m_perf = confusion_and_scores(gt, gt)
    assert m_perf["tp"] == 2 and m_perf["fp"] == 0 and m_perf["fn"] == 0
    assert m_perf["precision"] == 1.0 and m_perf["recall"] == 1.0
    assert m_perf["f1"] == 1.0 and m_perf["iou"] == 1.0

    # All missed
    all_false = np.zeros((4, 4), dtype=bool)
    m_miss = confusion_and_scores(all_false, gt)
    assert m_miss["tp"] == 0 and m_miss["fp"] == 0 and m_miss["fn"] == 2
    assert m_miss["precision"] == 0.0 and m_miss["recall"] == 0.0 and m_miss["f1"] == 0.0 and m_miss["iou"] == 0.0

    # All false (disjoint prediction)
    disjoint = np.zeros((4, 4), dtype=bool)
    disjoint[3, 3] = True
    m_fp = confusion_and_scores(disjoint, gt)
    assert m_fp["tp"] == 0 and m_fp["fp"] == 1 and m_fp["fn"] == 2
    assert m_fp["precision"] == 0.0 and m_fp["recall"] == 0.0 and m_fp["f1"] == 0.0 and m_fp["iou"] == 0.0

    # Expand blocks to pixels shape check
    bmask = np.zeros((16, 16), dtype=bool)
    bmask[0, 0] = True
    pmask = expand_blocks_to_pixels(bmask)
    assert pmask.shape == (256, 256)
    assert int(np.sum(pmask)) == 256


def test_wilson_ci_hand_computed():
    z = 1.959963984540054
    z2 = z * z
    w0 = wilson_ci(0, 50)
    assert w0["rate"] == 0.0
    assert w0["ci_low"] == 0.0
    assert w0["ci_high"] == pytest.approx(z2 / (50.0 + z2), rel=1e-12, abs=1e-12)

    w50 = wilson_ci(50, 50)
    assert w50["rate"] == 1.0
    assert w50["ci_low"] == pytest.approx(50.0 / (50.0 + z2), rel=1e-12, abs=1e-12)
    assert w50["ci_high"] == 1.0


def test_no_qiskit_imported_by_benchmark_modules():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, qsf2.attacks, qsf2.metrics, qsf2.scheme; assert 'qiskit' not in sys.modules and 'qiskit_aer' not in sys.modules",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dual_gt_extra_flags_and_resolution_bound():
    from qsf2.crypto import BLOCK, block_sites

    wm = np.full((256, 256), 100, dtype=np.uint8)
    K = bytes(range(32))

    # Block (0, 0) [b=0]: flip LSB at a payload site -> class (i)
    # Block (0, 1) [b=1]: flip LSB at a non-site pixel -> class (ii)
    # Block (0, 2) [b=2]: no pixel changed at all -> class (iii)
    # Block (1, 0) [b=16]: flip LSB at a non-site pixel, NOT flagged -> LSB-only miss
    atk = wm.copy()
    sites_b0 = block_sites(K, 0)
    r0, c0 = divmod(int(sites_b0[0]), BLOCK)
    atk[r0, c0] ^= np.uint8(0x01)

    sites_b1 = set(int(s) for s in block_sites(K, 1))
    non_site_b1 = next(s for s in range(256) if s not in sites_b1)
    r1, c1 = divmod(non_site_b1, BLOCK)
    atk[r1, 16 + c1] ^= np.uint8(0x01)

    atk[16, 0] ^= np.uint8(0x01)

    px_content = pixel_ground_truth(wm, atk)
    gt_content = block_ground_truth(px_content)
    px_any = pixel_changed_any(wm, atk)
    gt_pixel = block_ground_truth(px_any)

    assert int(np.sum(gt_content)) == 0
    assert int(np.sum(gt_pixel)) == 3  # blocks (0,0), (0,1), (1,0)

    tamper_map = np.zeros((16, 16), dtype=bool)
    tamper_map[0, 0] = True
    tamper_map[0, 1] = True
    tamper_map[0, 2] = True

    miss = lsb_only_miss_stats(tamper_map, gt_pixel)
    assert miss["lsb_only_miss_count"] == 1
    assert miss["gt_pixel_blocks"] == 3

    ef = classify_extra_flags(tamper_map, gt_content, px_any, K)
    assert ef["class_i"] == 1
    assert ef["class_ii"] == 1
    assert ef["class_iii"] == 1
    assert ef["class_iii_blocks"] == [[0, 2]]

    # Resolution bound: 1x1 pixel change in 16x16 block -> bound = 1/256
    hi = wm.copy()
    hi[5, 5] ^= np.uint8(1 << 3)
    px_hi = pixel_ground_truth(wm, hi)
    assert resolution_bound_iou(px_hi) == pytest.approx(1.0 / 256.0, rel=1e-12)


def test_real_scheme_equivalence_50_images():
    import json
    from PIL import Image
    from phase3a.run_phase3a import embed_classical, verify_classical
    from qsf2.crypto import kem_keygen
    from qsf2.scheme import embed, verify

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50

    imgs = [np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8) for e in entries]
    master_seed = 3100
    ek, dk = kem_keygen(seed=master_seed)

    for i, img in enumerate(imgs):
        seed_i = master_seed + i
        res_inline = embed_classical(img, ek, seed=seed_i)
        res_scheme = embed(img, ek, seed=seed_i, mode="classical")
        assert np.array_equal(res_scheme.watermarked, res_inline.watermarked)
        assert res_scheme.ct == res_inline.ct

        wm = res_scheme.watermarked
        ct = res_scheme.ct
        donor = imgs[(i + 1) % len(imgs)]

        # Clean + 10 seeded attack cases
        cases = [wm]
        cases.append(attack_blackout(wm, np.random.default_rng(10000 + i * 10 + 0), 8)[0])
        cases.append(attack_blackout(wm, np.random.default_rng(10000 + i * 10 + 1), 16)[0])
        cases.append(attack_blackout(wm, np.random.default_rng(10000 + i * 10 + 2), 32)[0])
        cases.append(attack_blackout(wm, np.random.default_rng(10000 + i * 10 + 3), 64)[0])
        cases.append(attack_copy_move(wm, np.random.default_rng(10000 + i * 10 + 4), 16)[0])
        cases.append(attack_copy_move(wm, np.random.default_rng(10000 + i * 10 + 5), 32)[0])
        cases.append(attack_splice(wm, np.random.default_rng(10000 + i * 10 + 6), 16, donor, "donor")[0])
        cases.append(attack_splice(wm, np.random.default_rng(10000 + i * 10 + 7), 32, donor, "donor")[0])
        cases.append(attack_telea_inpaint(wm, np.random.default_rng(10000 + i * 10 + 8), side=16, blob=False)[0])
        cases.append(attack_telea_inpaint(wm, np.random.default_rng(10000 + i * 10 + 9), blob=True)[0])

        for cand in cases:
            v_inline = verify_classical(cand, dk, ct)
            v_scheme = verify(cand, dk, ct, mode="classical")
            assert v_scheme.authentic_global == v_inline.authentic_global
            assert v_scheme.authentic_strict == v_inline.authentic_strict
            assert np.array_equal(v_scheme.tamper_map, v_inline.tamper_map)
            assert v_scheme.n_flagged == v_inline.n_flagged
            assert v_scheme.dbit_mismatch_total == v_inline.dbit_mismatch_total
            assert np.array_equal(v_scheme.mismatch_counts > 0, v_scheme.tamper_map)
            assert np.allclose(v_scheme.tamper_score, v_scheme.mismatch_counts / 32.0)
            assert int(np.sum(v_scheme.dbit_mismatch_map)) == v_scheme.dbit_mismatch_total
