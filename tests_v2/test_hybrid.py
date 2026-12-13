"""Tests for Phase 4a hybrid post-quantum constructions (qsf2/hybrid.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    block_digests,
    block_payload_bits,
    canonical,
    global_digest,
    kem_decaps,
    kem_encaps,
    kem_keygen,
    sig_keygen,
)
from qsf2.hybrid import (
    A_SITES_PER_BLOCK,
    A_STREAM_BITS,
    A_TABLE_BYTES,
    A_TOTAL_SITES,
    B_CRED_SITES_PER_BLOCK,
    B_PAYLOAD_SITES_PER_BLOCK,
    B_STREAM_BITS,
    B_TOTAL_CRED_SITES,
    BLOCKS_PER_SIDE,
    CT_BYTES,
    FRAMING_BITS,
    FRAMING_BYTES,
    SIG_BYTES,
    _read_site_bits,
    _sites_to_mask,
    block_digests_masked,
    block_payload_bits_masked,
    embed_A,
    embed_B,
    global_digest_masked,
    mask_canonical,
    sites_A,
    sites_B_credential,
    sites_B_payload,
    verify_A,
    verify_B,
)


def _load_smoke_images(n: int = 4) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    seen: set[str] = set()
    imgs: list[np.ndarray] = []
    for e in entries:
        if e["dataset"] not in seen:
            seen.add(e["dataset"])
            imgs.append(np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8))
    if n > len(imgs):
        imgs.append(np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8))
    return imgs[:n]


def _load_corpus_images(limit: int = 20) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return [
        np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8)
        for e in manifest["entries"][:limit]
    ]


def test_T1_equivalence_with_crypto_all_pixels_masked():
    imgs = _load_corpus_images(10)
    all_mask = np.ones((IMG, IMG), dtype=bool)
    for img in imgs:
        assert np.array_equal(mask_canonical(img, all_mask), canonical(img))
        assert global_digest_masked(img, all_mask) == global_digest(img)
        assert block_digests_masked(img, all_mask) == block_digests(img)
        assert np.array_equal(block_payload_bits_masked(img, all_mask), block_payload_bits(img))


def test_T2_site_set_properties():
    s_a = sites_A()
    assert len(s_a) == N_BLOCKS
    for b in range(N_BLOCKS):
        assert len(s_a[b]) == A_SITES_PER_BLOCK
        assert len(set(s_a[b])) == A_SITES_PER_BLOCK
        assert all(0 <= s < 256 for s in s_a[b])
    assert s_a == sites_A()

    s_b_cred = sites_B_credential()
    assert len(s_b_cred) == N_BLOCKS
    for b in range(N_BLOCKS):
        assert len(s_b_cred[b]) == B_CRED_SITES_PER_BLOCK
        assert len(set(s_b_cred[b])) == B_CRED_SITES_PER_BLOCK
        assert all(0 <= s < 256 for s in s_b_cred[b])
    assert s_b_cred == sites_B_credential()

    ek, dk = kem_keygen(seed=4101)
    ct1, k1 = kem_encaps(ek, seed=4102)
    ct2, k2 = kem_encaps(ek, seed=4103)
    assert kem_decaps(dk, ct1) == k1

    p1 = sites_B_payload(k1, s_b_cred)
    p1_again = sites_B_payload(kem_decaps(dk, ct1), s_b_cred)
    p2 = sites_B_payload(k2, s_b_cred)
    assert p1 == p1_again
    assert p1 != p2

    for b in range(N_BLOCKS):
        assert len(p1[b]) == B_PAYLOAD_SITES_PER_BLOCK
        assert len(set(p1[b])) == B_PAYLOAD_SITES_PER_BLOCK
        assert set(s_b_cred[b]).isdisjoint(p1[b])
        assert set(s_b_cred[b]).isdisjoint(p2[b])


def test_T3_clean_roundtrip_4_smoke_images():
    imgs = _load_smoke_images(4)
    ek, dk = kem_keygen(seed=4201)
    pk, sk = sig_keygen(seed=4202)
    s_a = sites_A()
    s_b_cred = sites_B_credential()

    for idx, img in enumerate(imgs):
        res_a = embed_A(img, sk, seed=4210 + idx)
        wm_a = res_a["watermarked"]
        ver_a = verify_A(wm_a, pk)
        assert ver_a["authentic_strict"] is True
        assert ver_a["sig_valid"] is True
        assert ver_a["framing_ok"] is True
        assert ver_a["n_flagged"] == 0
        assert ver_a["flagged_blocks"] == []
        # Verify every embedded bit reads back identically
        bits_a = _read_site_bits(wm_a, s_a)
        assert bits_a.size == A_TOTAL_SITES
        assert np.all(bits_a[A_STREAM_BITS:] == 0)

        res_b = embed_B(img, ek, sk, seed=4220 + idx)
        wm_b = res_b["watermarked"]
        ver_b = verify_B(wm_b, dk, pk)
        assert ver_b["authentic_strict"] is True
        assert ver_b["sig_valid"] is True
        assert ver_b["framing_ok"] is True
        assert ver_b["authentic_global"] is True
        assert ver_b["n_flagged"] == 0
        assert ver_b["flagged_blocks"] == []
        assert ver_b["dbit_mismatch_total"] == 0
        cred_bits_b = _read_site_bits(wm_b, s_b_cred)
        assert cred_bits_b.size == B_TOTAL_CRED_SITES
        assert np.all(cred_bits_b[B_STREAM_BITS:] == 0)
        ct_rec = np.packbits(cred_bits_b[FRAMING_BITS : FRAMING_BITS + CT_BYTES * 8], bitorder="big").tobytes()
        assert ct_rec == res_b["ct"]


def test_T4_non_site_lsb_flips_200_per_variant():
    img = _load_smoke_images(1)[0]
    ek, dk = kem_keygen(seed=4301)
    pk, sk = sig_keygen(seed=4302)

    wm_a = embed_A(img, sk, seed=4303)["watermarked"]
    mask_a = _sites_to_mask(sites_A())
    non_sites_a = np.argwhere(~mask_a)

    rng_a = np.random.default_rng(4304)
    picks_a = rng_a.choice(len(non_sites_a), size=200, replace=False)
    for idx in picks_a:
        y, x = int(non_sites_a[idx, 0]), int(non_sites_a[idx, 1])
        expected_b = (y // BLOCK) * BLOCKS_PER_SIDE + (x // BLOCK)
        atk = wm_a.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_A(atk, pk)
        assert res["authentic_strict"] is False
        assert res["flagged_blocks"] == [expected_b]

    res_b = embed_B(img, ek, sk, seed=4305)
    wm_b = res_b["watermarked"]
    K_b = kem_decaps(dk, res_b["ct"])
    cred_b = sites_B_credential()
    pay_b = sites_B_payload(K_b, cred_b)
    mask_b = _sites_to_mask([cred_b[b] + pay_b[b] for b in range(N_BLOCKS)])
    non_sites_b = np.argwhere(~mask_b)

    rng_b = np.random.default_rng(4306)
    picks_b = rng_b.choice(len(non_sites_b), size=200, replace=False)
    for idx in picks_b:
        y, x = int(non_sites_b[idx, 0]), int(non_sites_b[idx, 1])
        expected_b = (y // BLOCK) * BLOCKS_PER_SIDE + (x // BLOCK)
        atk = wm_b.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_B(atk, dk, pk)
        assert res["authentic_strict"] is False
        assert res["flagged_blocks"] == [expected_b]


def _site_coord_for_stream_bit(per_block_sites: list[list[int]], bit_idx: int) -> tuple[int, int, int]:
    per_block = len(per_block_sites[0])
    b = bit_idx // per_block
    s_idx = bit_idx % per_block
    by, bx = divmod(b, BLOCKS_PER_SIDE)
    r, c = divmod(int(per_block_sites[b][s_idx]), BLOCK)
    return by * BLOCK + r, bx * BLOCK + c, b


def test_T5_site_flips_all_regions():
    img = _load_smoke_images(1)[0]
    ek, dk = kem_keygen(seed=4401)
    pk, sk = sig_keygen(seed=4402)
    rng = np.random.default_rng(4403)

    wm_a = embed_A(img, sk, seed=4404)["watermarked"]
    s_a = sites_A()
    table_start = FRAMING_BITS
    table_end = FRAMING_BITS + A_TABLE_BYTES * 8
    sig_a_start = table_end
    sig_a_end = sig_a_start + SIG_BYTES * 8

    # A: table region
    a_table_det = 0
    a_table_flagged: list[int] = []
    for bit_idx in rng.choice(range(table_start, table_end), size=20, replace=False):
        y, x, _ = _site_coord_for_stream_bit(s_a, int(bit_idx))
        atk = wm_a.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_A(atk, pk)
        if not res["authentic_strict"]:
            a_table_det += 1
        a_table_flagged.append(res["n_flagged"])
    assert a_table_det == 20

    # A: signature region
    a_sig_det = 0
    a_sig_flagged: list[int] = []
    for bit_idx in rng.choice(range(sig_a_start, sig_a_end), size=20, replace=False):
        y, x, _ = _site_coord_for_stream_bit(s_a, int(bit_idx))
        atk = wm_a.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_A(atk, pk)
        if not res["authentic_strict"]:
            a_sig_det += 1
        a_sig_flagged.append(res["n_flagged"])
    assert a_sig_det == 20

    res_b = embed_B(img, ek, sk, seed=4405)
    wm_b = res_b["watermarked"]
    K_b = kem_decaps(dk, res_b["ct"])
    cred_b = sites_B_credential()
    pay_b = sites_B_payload(K_b, cred_b)

    # B: payload sites
    b_pay_det = 0
    b_pay_flagged: list[int] = []
    for b in rng.choice(N_BLOCKS, size=20, replace=False):
        s_idx = int(rng.integers(0, B_PAYLOAD_SITES_PER_BLOCK))
        by, bx = divmod(int(b), BLOCKS_PER_SIDE)
        r, c = divmod(int(pay_b[int(b)][s_idx]), BLOCK)
        atk = wm_b.copy()
        atk[by * BLOCK + r, bx * BLOCK + c] ^= np.uint8(1)
        res = verify_B(atk, dk, pk)
        if not res["authentic_strict"]:
            b_pay_det += 1
        b_pay_flagged.append(res["n_flagged"])
    assert b_pay_det == 20

    # B: ct region (changes decapsulated K via implicit rejection -> flags almost all blocks)
    ct_start = FRAMING_BITS
    ct_end = FRAMING_BITS + CT_BYTES * 8
    b_ct_det = 0
    b_ct_flagged: list[int] = []
    for bit_idx in rng.choice(range(ct_start, ct_end), size=20, replace=False):
        y, x, _ = _site_coord_for_stream_bit(cred_b, int(bit_idx))
        atk = wm_b.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_B(atk, dk, pk)
        if not res["authentic_strict"]:
            b_ct_det += 1
        b_ct_flagged.append(res["n_flagged"])
    assert b_ct_det == 20
    assert min(b_ct_flagged) >= 250

    # B: signature region
    sig_b_start = ct_end
    sig_b_end = sig_b_start + SIG_BYTES * 8
    b_sig_det = 0
    b_sig_flagged: list[int] = []
    for bit_idx in rng.choice(range(sig_b_start, sig_b_end), size=20, replace=False):
        y, x, _ = _site_coord_for_stream_bit(cred_b, int(bit_idx))
        atk = wm_b.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_B(atk, dk, pk)
        if not res["authentic_strict"]:
            b_sig_det += 1
        b_sig_flagged.append(res["n_flagged"])
    assert b_sig_det == 20

    print(
        f"\n[T5] A_table={a_table_det}/20 mean_flagged={np.mean(a_table_flagged):.2f} | "
        f"A_sig={a_sig_det}/20 mean_flagged={np.mean(a_sig_flagged):.2f} | "
        f"B_pay={b_pay_det}/20 mean_flagged={np.mean(b_pay_flagged):.2f} | "
        f"B_ct={b_ct_det}/20 mean_flagged={np.mean(b_ct_flagged):.2f} | "
        f"B_sig={b_sig_det}/20 mean_flagged={np.mean(b_sig_flagged):.2f}"
    )


def test_T6_forgery_suite():
    imgs = _load_corpus_images(21)
    ek_iss, dk_iss = kem_keygen(seed=4501)
    pk_iss, sk_iss = sig_keygen(seed=4502)
    ek_att, dk_att = kem_keygen(seed=4503)
    pk_att, sk_att = sig_keygen(seed=4504)

    wm_as = [embed_A(img, sk_iss, seed=4600 + i)["watermarked"] for i, img in enumerate(imgs)]
    wm_bs = [embed_B(img, ek_iss, sk_iss, seed=4700 + i)["watermarked"] for i, img in enumerate(imgs)]

    mask_a = _sites_to_mask(sites_A())
    mask_b_cred = _sites_to_mask(sites_B_credential())
    non_a = np.argwhere(~mask_a)
    non_b_cred = np.argwhere(~mask_b_cred)

    counts: dict[str, int] = {}
    n_inst = 20

    # (a) credential swap (Y's credential bits into X)
    c_a = c_b = 0
    for i in range(n_inst):
        atk_a = wm_as[i].copy()
        atk_a[mask_a] = (atk_a[mask_a] & np.uint8(0xFE)) | (wm_as[i + 1][mask_a] & np.uint8(1))
        if not verify_A(atk_a, pk_iss)["authentic_strict"]:
            c_a += 1

        atk_b = wm_bs[i].copy()
        atk_b[mask_b_cred] = (atk_b[mask_b_cred] & np.uint8(0xFE)) | (wm_bs[i + 1][mask_b_cred] & np.uint8(1))
        if not verify_B(atk_b, dk_iss, pk_iss)["authentic_strict"]:
            c_b += 1
    assert c_a == n_inst and c_b == n_inst
    counts["a_cred_swap_A"] = c_a
    counts["a_cred_swap_B"] = c_b

    # (b) block transplant (full 16x16 block from Y into X)
    c_a = c_b = 0
    for i in range(n_inst):
        by, bx = divmod((i * 13) % N_BLOCKS, BLOCKS_PER_SIDE)
        y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK
        atk_a = wm_as[i].copy()
        atk_a[y0:y1, x0:x1] = wm_as[i + 1][y0:y1, x0:x1]
        if not verify_A(atk_a, pk_iss)["authentic_strict"]:
            c_a += 1

        atk_b = wm_bs[i].copy()
        atk_b[y0:y1, x0:x1] = wm_bs[i + 1][y0:y1, x0:x1]
        if not verify_B(atk_b, dk_iss, pk_iss)["authentic_strict"]:
            c_b += 1
    assert c_a == n_inst and c_b == n_inst
    counts["b_block_transplant_A"] = c_a
    counts["b_block_transplant_B"] = c_b

    # (c) signature/credential stripping (zero all credential sites)
    c_a = c_b = 0
    for i in range(n_inst):
        atk_a = wm_as[i].copy()
        atk_a[mask_a] &= np.uint8(0xFE)
        if not verify_A(atk_a, pk_iss)["authentic_strict"]:
            c_a += 1

        atk_b = wm_bs[i].copy()
        atk_b[mask_b_cred] &= np.uint8(0xFE)
        if not verify_B(atk_b, dk_iss, pk_iss)["authentic_strict"]:
            c_b += 1
    assert c_a == n_inst and c_b == n_inst
    counts["c_cred_strip_A"] = c_a
    counts["c_cred_strip_B"] = c_b

    # (d) content change keeping credentials (visible edit outside cred sites)
    c_a = c_b = 0
    for i in range(n_inst):
        ya, xa = int(non_a[i * 50, 0]), int(non_a[i * 50, 1])
        atk_a = wm_as[i].copy()
        atk_a[ya, xa] ^= np.uint8(0x20)
        if not verify_A(atk_a, pk_iss)["authentic_strict"]:
            c_a += 1

        yb, xb = int(non_b_cred[i * 50, 0]), int(non_b_cred[i * 50, 1])
        atk_b = wm_bs[i].copy()
        atk_b[yb, xb] ^= np.uint8(0x20)
        if not verify_B(atk_b, dk_iss, pk_iss)["authentic_strict"]:
            c_b += 1
    assert c_a == n_inst and c_b == n_inst
    counts["d_content_change_A"] = c_a
    counts["d_content_change_B"] = c_b

    # (e) re-embed attack under attacker's fresh keys, verify under issuer keys
    c_a = c_b = 0
    for i in range(n_inst):
        stripped_a = wm_as[i] & np.uint8(0xFE)
        re_a = embed_A(stripped_a, sk_att, seed=4800 + i)["watermarked"]
        if not verify_A(re_a, pk_iss)["authentic_strict"]:
            c_a += 1

        stripped_b = wm_bs[i] & np.uint8(0xFE)
        re_b = embed_B(stripped_b, ek_att, sk_att, seed=4900 + i)["watermarked"]
        if not verify_B(re_b, dk_iss, pk_iss)["authentic_strict"]:
            c_b += 1
    assert c_a == n_inst and c_b == n_inst
    counts["e_reembed_A"] = c_a
    counts["e_reembed_B"] = c_b

    # (f) wrong dk (B) and wrong pk (A and B)
    c_pk_a = c_pk_b = c_dk_b = 0
    for i in range(n_inst):
        if not verify_A(wm_as[i], pk_att)["authentic_strict"]:
            c_pk_a += 1
        if not verify_B(wm_bs[i], dk_iss, pk_att)["authentic_strict"]:
            c_pk_b += 1
        if not verify_B(wm_bs[i], dk_att, pk_iss)["authentic_strict"]:
            c_dk_b += 1
    assert c_pk_a == n_inst and c_pk_b == n_inst and c_dk_b == n_inst
    counts["f_wrong_pk_A"] = c_pk_a
    counts["f_wrong_pk_B"] = c_pk_b
    counts["f_wrong_dk_B"] = c_dk_b

    # (g) cross-variant: A fed to verify_B, B fed to verify_A -> normal dict, authentic_strict False
    c_ab = c_ba = 0
    for i in range(n_inst):
        r_ab = verify_B(wm_as[i], dk_iss, pk_iss)
        assert isinstance(r_ab, dict) and r_ab["authentic_strict"] is False
        c_ab += 1

        r_ba = verify_A(wm_bs[i], pk_iss)
        assert isinstance(r_ba, dict) and r_ba["authentic_strict"] is False
        c_ba += 1
    assert c_ab == n_inst and c_ba == n_inst
    counts["g_cross_A_to_verify_B"] = c_ab
    counts["g_cross_B_to_verify_A"] = c_ba

    print("\n[T6] Forgery detection counts (out of 20):", json.dumps(counts))


def test_T7_determinism():
    img = _load_smoke_images(1)[0]
    ek, _ = kem_keygen(seed=4951)
    _, sk = sig_keygen(seed=4952)

    a1 = embed_A(img, sk, seed=100)["watermarked"]
    a2 = embed_A(img, sk, seed=100)["watermarked"]
    a3 = embed_A(img, sk, seed=101)["watermarked"]
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, a3)

    b1 = embed_B(img, ek, sk, seed=200)
    b2 = embed_B(img, ek, sk, seed=200)
    b3 = embed_B(img, ek, sk, seed=201)
    assert np.array_equal(b1["watermarked"], b2["watermarked"])
    assert b1["ct"] == b2["ct"]
    assert not np.array_equal(b1["watermarked"], b3["watermarked"])
    assert b1["ct"] != b3["ct"]

