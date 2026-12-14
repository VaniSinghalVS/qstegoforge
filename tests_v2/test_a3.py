"""Tests for Phase 5c Variant A3 (qsf2/a3.py)."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.a3 import _assert_site_accounting, embed_A3, verify_A3
from qsf2.attacks import (
    attack_blackout,
    attack_copy_move,
    attack_splice,
    attack_telea_inpaint,
)
from qsf2.crypto import IMG, kem_decaps, kem_keygen, sig_keygen
from qsf2.hybrid import (
    B_CRED_SITES_PER_BLOCK,
    B_STREAM_BITS,
    B_TOTAL_CRED_SITES,
    BLOCKS_PER_SIDE as B_BPS,
    embed_B,
    sites_B_credential,
    verify_B,
)
from qsf2.sweep import (
    CRED_STREAM_BITS,
    _cached_sites_and_mask,
    block_digests_masked_s,
    embed_sweep,
    sweep_config,
    verify_sweep,
)

S_VALUES = (8, 16, 32)
D_VALUES = (8, 16, 24, 32)


def _load_images(n: int = 21) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return [
        np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8)
        for e in manifest["entries"][:n]
    ]


def test_T1_localization_lock_all_12_configs():
    imgs = _load_images(20)
    pk, sk = sig_keygen(seed=8201)

    for s in S_VALUES:
        for d in D_VALUES:
            for i in range(20):
                wm_sw = embed_sweep(imgs[i], s, d, sk, seed=8210 + i)["watermarked"]
                donor = imgs[(i + 1) % 20]
                attacks = [
                    attack_blackout(wm_sw, np.random.default_rng(8300 + i * 5 + 0), 32)[0],
                    attack_copy_move(wm_sw, np.random.default_rng(8300 + i * 5 + 1), 32)[0],
                    attack_splice(wm_sw, np.random.default_rng(8300 + i * 5 + 2), 32, donor, "donor")[0],
                    attack_telea_inpaint(wm_sw, np.random.default_rng(8300 + i * 5 + 3), side=32, blob=False)[0],
                    attack_telea_inpaint(wm_sw, np.random.default_rng(8300 + i * 5 + 4), blob=True)[0],
                ]
                for atk in attacks:
                    v_sw = verify_sweep(atk, s, d, pk)
                    v_a3 = verify_A3(atk, s, d, pk)
                    assert v_a3["flagged_blocks"] == v_sw["flagged_blocks"]
                    if not v_sw["authentic_strict"]:
                        assert v_a3["authentic_strict"] is False


def test_T2_clean_roundtrip_and_site_accounting_all_12_configs():
    img = _load_images(1)[0]
    pk, sk = sig_keygen(seed=8401)
    for s in S_VALUES:
        for d in D_VALUES:
            cfg = sweep_config(s, d)
            pad_sites = _assert_site_accounting(cfg)
            assert pad_sites == (cfg["n_blocks"] * cfg["c"] - CRED_STREAM_BITS)
            res = embed_A3(img, s, d, sk, seed=8410)
            vr = verify_A3(res["watermarked"], s, d, pk)
            assert vr["authentic_strict"] is True
            assert vr["sig_valid"] is True
            assert vr["framing_ok"] is True
            assert vr["pad_ok"] is True
            assert vr["n_flagged"] == 0


def test_T3_pad_flips_a3_vs_sweep_and_variant_b():
    img = _load_images(1)[0]
    ek, dk = kem_keygen(seed=8500)
    pk, sk = sig_keygen(seed=8501)
    rng = np.random.default_rng(8502)

    pad_report: dict[str, dict[str, int]] = {}
    for s in S_VALUES:
        for d in D_VALUES:
            cfg = sweep_config(s, d)
            n_blocks = cfg["n_blocks"]
            bps = cfg["blocks_per_side"]
            c = cfg["c"]
            total_cred = n_blocks * c
            pad_range = range(CRED_STREAM_BITS, total_cred)
            assert len(pad_range) >= 20

            sites, _ = _cached_sites_and_mask(s, d)
            wm_a3 = embed_A3(img, s, d, sk, seed=8510)["watermarked"]
            wm_sw = embed_sweep(img, s, d, sk, seed=8510)["watermarked"]

            det_a3 = 0
            det_sw = 0
            picks = rng.choice(pad_range, size=20, replace=False)
            for bit_idx in picks:
                b = int(bit_idx) // c
                j = d + (int(bit_idx) % c)
                by, bx = divmod(b, bps)
                r, col = divmod(int(sites[b][j]), s)
                y, x = by * s + r, bx * s + col

                atk_a3 = wm_a3.copy()
                atk_a3[y, x] ^= np.uint8(1)
                vr_a3 = verify_A3(atk_a3, s, d, pk)
                assert vr_a3["pad_ok"] is False
                assert vr_a3["framing_ok"] is False
                assert vr_a3["authentic_strict"] is False
                det_a3 += 1

                atk_sw = wm_sw.copy()
                atk_sw[y, x] ^= np.uint8(1)
                vr_sw = verify_sweep(atk_sw, s, d, pk)
                if not vr_sw["authentic_strict"]:
                    det_sw += 1

            assert det_a3 == 20
            pad_report[f"s{s}_d{d}"] = {"a3_detected": det_a3, "sweep_detected": det_sw, "trials": 20}

    # Also test Variant B credential pad sites (48 pad bits)
    wm_b = embed_B(img, ek, sk, seed=8520)["watermarked"]
    cred_b = sites_B_credential()
    det_b = 0
    for bit_idx in rng.choice(range(B_STREAM_BITS, B_TOTAL_CRED_SITES), size=20, replace=False):
        b = int(bit_idx) // B_CRED_SITES_PER_BLOCK
        j = int(bit_idx) % B_CRED_SITES_PER_BLOCK
        by, bx = divmod(b, B_BPS)
        r, col = divmod(int(cred_b[b][j]), 16)
        atk_b = wm_b.copy()
        atk_b[by * 16 + r, bx * 16 + col] ^= np.uint8(1)
        vr_b = verify_B(atk_b, dk, pk)
        if not vr_b["authentic_strict"]:
            det_b += 1
    pad_report["variant_B"] = {"b_detected": det_b, "trials": 20}
    print("\n[T3_PAD_FLIPS]", json.dumps(pad_report))


def test_T4_non_adaptive_forgery_suite():
    imgs = _load_images(21)
    pk_iss, sk_iss = sig_keygen(seed=8601)
    pk_att, sk_att = sig_keygen(seed=8602)

    results_t4: dict[str, dict[str, int]] = {}
    for s, d in ((16, 32), (8, 8)):
        cfg = sweep_config(s, d)
        bps = cfg["blocks_per_side"]
        n_blocks = cfg["n_blocks"]
        sites, site_mask = _cached_sites_and_mask(s, d)
        non_sites = np.argwhere(~site_mask)

        cred_mask = np.zeros((IMG, IMG), dtype=bool)
        for b in range(n_blocks):
            by, bx = divmod(b, bps)
            y0, x0 = by * s, bx * s
            for off in sites[b][d:]:
                r, col = divmod(int(off), s)
                cred_mask[y0 + r, x0 + col] = True

        wms = [embed_A3(imgs[i], s, d, sk_iss, seed=8700 + i)["watermarked"] for i in range(21)]
        counts: dict[str, int] = {}

        # cred_swap
        c = 0
        for i in range(20):
            atk = wms[i].copy()
            atk[cred_mask] = (atk[cred_mask] & np.uint8(0xFE)) | (wms[i + 1][cred_mask] & np.uint8(1))
            if not verify_A3(atk, s, d, pk_iss)["authentic_strict"]:
                c += 1
        assert c == 20
        counts["cred_swap"] = c

        # block_transplant
        c = 0
        for i in range(20):
            by, bx = divmod((i * 17) % n_blocks, bps)
            y0, y1, x0, x1 = by * s, (by + 1) * s, bx * s, (bx + 1) * s
            atk = wms[i].copy()
            atk[y0:y1, x0:x1] = wms[i + 1][y0:y1, x0:x1]
            if not verify_A3(atk, s, d, pk_iss)["authentic_strict"]:
                c += 1
        assert c == 20
        counts["block_transplant"] = c

        # sig_strip
        c = 0
        for i in range(20):
            atk = wms[i].copy()
            atk[cred_mask] &= np.uint8(0xFE)
            if not verify_A3(atk, s, d, pk_iss)["authentic_strict"]:
                c += 1
        assert c == 20
        counts["sig_strip"] = c

        # content_change keeping credentials
        c = 0
        for i in range(20):
            y, x = int(non_sites[i * 50, 0]), int(non_sites[i * 50, 1])
            atk = wms[i].copy()
            atk[y, x] ^= np.uint8(0x20)
            if not verify_A3(atk, s, d, pk_iss)["authentic_strict"]:
                c += 1
        assert c == 20
        counts["content_change"] = c

        # reembed with attacker keys
        c = 0
        for i in range(20):
            stripped = (wms[i] & np.uint8(0xFE)).astype(np.uint8)
            re = embed_A3(stripped, s, d, sk_att, seed=8800 + i)["watermarked"]
            if not verify_A3(re, s, d, pk_iss)["authentic_strict"]:
                c += 1
        assert c == 20
        counts["reembed_attacker"] = c

        # wrong pk
        c = 0
        for i in range(20):
            if not verify_A3(wms[i], s, d, pk_att)["authentic_strict"]:
                c += 1
        assert c == 20
        counts["wrong_pk"] = c

        # table_forgery: edit block 0 AND overwrite its own d-bit table entry with new M-digest
        c = 0
        non_site_0 = next(off for off in range(s * s) if off not in set(sites[0]))
        r0, c0 = divmod(non_site_0, s)
        for i in range(20):
            atk = wms[i].copy()
            atk[r0, c0] ^= np.uint8(0x20)
            new_d0 = block_digests_masked_s(atk, site_mask, s, d // 8)[0]
            new_bits = np.unpackbits(np.frombuffer(new_d0, dtype=np.uint8), bitorder="big")
            for j in range(d):
                rj, cj = divmod(int(sites[0][j]), s)
                atk[rj, cj] = np.uint8((int(atk[rj, cj]) & 0xFE) | int(new_bits[j]))
            res = verify_A3(atk, s, d, pk_iss)
            assert res["n_flagged"] == 0
            assert res["sig_valid"] is False
            assert res["authentic_strict"] is False
            c += 1
        assert c == 20
        counts["table_forgery"] = c
        results_t4[f"s{s}_d{d}"] = counts

    print("\n[T4_FORGERY]", json.dumps(results_t4))


def test_T5_determinism_and_no_secret_in_verify():
    sig = inspect.signature(verify_A3)
    assert list(sig.parameters.keys()) == ["img", "s", "d", "pk"]

    img = _load_images(1)[0]
    _, sk = sig_keygen(seed=8901)
    w1 = embed_A3(img, 16, 32, sk, seed=10)["watermarked"]
    w2 = embed_A3(img, 16, 32, sk, seed=10)["watermarked"]
    w3 = embed_A3(img, 16, 32, sk, seed=11)["watermarked"]
    assert np.array_equal(w1, w2)
    assert not np.array_equal(w1, w3)

