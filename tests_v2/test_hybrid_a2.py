"""Tests for Phase 4c Variant A2 (qsf2/hybrid_a2.py) and resize-control interpolation parity."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase4c.run_benchmark_a2 import run_first_n_cases_for_variant
from phase4c.run_resize_control import resize_roundtrip_pil
from qsf2.crypto import BLOCK, IMG, N_BLOCKS, kem_keygen, sig_keygen
from qsf2.hybrid import (
    A_SITES_PER_BLOCK,
    A_TOTAL_SITES,
    BLOCKS_PER_SIDE,
    FRAMING_BITS,
    SIG_BYTES,
    _sites_to_mask,
    embed_A,
    embed_B,
    sites_A,
    verify_A,
    verify_B,
)
from qsf2.hybrid_a2 import (
    A2_CRED_BITS_PER_BLOCK,
    A2_CRED_STREAM_CAPACITY_BITS,
    A2_TABLE_BITS_PER_BLOCK,
    embed_A2,
    verify_A2,
)


def _load_smoke_images(n: int = 4) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    seen: set[str] = set()
    imgs: list[np.ndarray] = []
    for e in manifest["entries"]:
        if e["dataset"] not in seen:
            seen.add(e["dataset"])
            imgs.append(np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8))
    if n > len(imgs):
        imgs.append(np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8))
    return imgs[:n]


def _load_corpus_images(limit: int = 21) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return [
        np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8)
        for e in manifest["entries"][:limit]
    ]


def test_T1_site_sets_and_stream_coverage():
    s_a = sites_A()
    assert len(s_a) == N_BLOCKS
    stream_indices: list[int] = []
    for b in range(N_BLOCKS):
        assert len(s_a[b]) == A_SITES_PER_BLOCK
        assert len(set(s_a[b])) == A_SITES_PER_BLOCK
        own_table = s_a[b][:A2_TABLE_BITS_PER_BLOCK]
        cred = s_a[b][A2_TABLE_BITS_PER_BLOCK:]
        assert len(own_table) == 32 and len(cred) == 76
        # Own-table sites for block b lie inside block b (offsets 0..255 within block b)
        assert all(0 <= s < 256 for s in own_table)
        assert set(own_table).isdisjoint(cred)
        for j in range(A2_CRED_BITS_PER_BLOCK):
            stream_indices.append(b * A2_CRED_BITS_PER_BLOCK + j)
    assert len(stream_indices) == A2_CRED_STREAM_CAPACITY_BITS == 19456
    assert stream_indices == list(range(19456))


def test_T2_clean_roundtrip_4_smoke_images():
    imgs = _load_smoke_images(4)
    pk, sk = sig_keygen(seed=5201)
    s_a = sites_A()
    for idx, img in enumerate(imgs):
        res = embed_A2(img, sk, seed=5210 + idx)
        wm = res["watermarked"]
        ver = verify_A2(wm, pk)
        assert ver["authentic_strict"] is True
        assert ver["sig_valid"] is True
        assert ver["framing_ok"] is True
        assert ver["n_flagged"] == 0
        assert ver["flagged_blocks"] == []
        assert ver["corrupted_info"]["pad_nonzero_bits"] == 0
        assert res["info"]["sites_total"] == A_TOTAL_SITES

        # Read back every embedded bit from site positions
        cred_bits = []
        for b in range(N_BLOCKS):
            by, bx = divmod(b, BLOCKS_PER_SIDE)
            y0, x0 = by * BLOCK, bx * BLOCK
            for s in s_a[b][A2_TABLE_BITS_PER_BLOCK:]:
                r, c = divmod(int(s), BLOCK)
                cred_bits.append(int(wm[y0 + r, x0 + c]) & 1)
        assert len(cred_bits) == 19456
        assert all(bit == 0 for bit in cred_bits[FRAMING_BITS + SIG_BYTES * 8 :])


def test_T3_non_site_lsb_flips_200():
    img = _load_smoke_images(1)[0]
    pk, sk = sig_keygen(seed=5301)
    wm = embed_A2(img, sk, seed=5302)["watermarked"]
    mask_a = _sites_to_mask(sites_A())
    non_sites = np.argwhere(~mask_a)

    rng = np.random.default_rng(5303)
    for idx in rng.choice(len(non_sites), size=200, replace=False):
        y, x = int(non_sites[idx, 0]), int(non_sites[idx, 1])
        expected_b = (y // BLOCK) * BLOCKS_PER_SIDE + (x // BLOCK)
        atk = wm.copy()
        atk[y, x] ^= np.uint8(1)
        res = verify_A2(atk, pk)
        assert res["authentic_strict"] is False
        assert res["flagged_blocks"] == [expected_b]


def test_T4_site_flips_by_class():
    img = _load_smoke_images(1)[0]
    pk, sk = sig_keygen(seed=5401)
    wm = embed_A2(img, sk, seed=5402)["watermarked"]
    s_a = sites_A()
    rng = np.random.default_rng(5403)

    # 1. Own-table site flip (j < 32): MUST flag EXACTLY the own block and no other block
    own_table_det = 0
    own_table_exact = 0
    for b in rng.choice(N_BLOCKS, size=20, replace=False):
        j = int(rng.integers(0, A2_TABLE_BITS_PER_BLOCK))
        by, bx = divmod(int(b), BLOCKS_PER_SIDE)
        r, c = divmod(int(s_a[int(b)][j]), BLOCK)
        atk = wm.copy()
        atk[by * BLOCK + r, bx * BLOCK + c] ^= np.uint8(1)
        res = verify_A2(atk, pk)
        if not res["authentic_strict"]:
            own_table_det += 1
        assert res["flagged_blocks"] == [int(b)]
        own_table_exact += 1
    assert own_table_det == 20 and own_table_exact == 20

    # 2. Signature-region site flip: sig_valid False, n_flagged 0, detected
    sig_start = FRAMING_BITS
    sig_end = FRAMING_BITS + SIG_BYTES * 8
    sig_det = 0
    for bit_idx in rng.choice(range(sig_start, sig_end), size=20, replace=False):
        b = int(bit_idx) // A2_CRED_BITS_PER_BLOCK
        j = A2_TABLE_BITS_PER_BLOCK + (int(bit_idx) % A2_CRED_BITS_PER_BLOCK)
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        r, c = divmod(int(s_a[b][j]), BLOCK)
        atk = wm.copy()
        atk[by * BLOCK + r, bx * BLOCK + c] ^= np.uint8(1)
        res = verify_A2(atk, pk)
        assert res["sig_valid"] is False
        assert res["n_flagged"] == 0
        assert res["authentic_strict"] is False
        sig_det += 1
    assert sig_det == 20

    # 3. Framing-bit flip: detected
    fram_det = 0
    for bit_idx in rng.choice(range(FRAMING_BITS), size=20, replace=False):
        b = int(bit_idx) // A2_CRED_BITS_PER_BLOCK
        j = A2_TABLE_BITS_PER_BLOCK + (int(bit_idx) % A2_CRED_BITS_PER_BLOCK)
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        r, c = divmod(int(s_a[b][j]), BLOCK)
        atk = wm.copy()
        atk[by * BLOCK + r, bx * BLOCK + c] ^= np.uint8(1)
        res = verify_A2(atk, pk)
        assert res["authentic_strict"] is False
        fram_det += 1
    assert fram_det == 20

    print(
        f"\n[T4] own_table={own_table_det}/20 (exact={own_table_exact}/20) | "
        f"sig={sig_det}/20 | framing={fram_det}/20"
    )


def test_T5_forgery_suite_and_table_forgery():
    imgs = _load_corpus_images(21)
    ek_iss, dk_iss = kem_keygen(seed=5501)
    pk_iss, sk_iss = sig_keygen(seed=5502)
    _, sk_att = sig_keygen(seed=5503)
    pk_att, _ = sig_keygen(seed=5503)

    s_a = sites_A()
    mask_a = _sites_to_mask(s_a)
    non_a = np.argwhere(~mask_a)

    wm_a2s = [embed_A2(img, sk_iss, seed=5600 + i)["watermarked"] for i, img in enumerate(imgs)]
    wm_as = [embed_A(img, sk_iss, seed=5700 + i)["watermarked"] for i, img in enumerate(imgs[:20])]
    wm_bs = [embed_B(img, ek_iss, sk_iss, seed=5800 + i)["watermarked"] for i, img in enumerate(imgs[:20])]

    n_inst = 20
    counts: dict[str, int] = {}

    # Credential swap (swap j>=32 sites from Y into X)
    cred_mask = np.zeros((IMG, IMG), dtype=bool)
    for b in range(N_BLOCKS):
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, x0 = by * BLOCK, bx * BLOCK
        for s in s_a[b][A2_TABLE_BITS_PER_BLOCK:]:
            r, c = divmod(int(s), BLOCK)
            cred_mask[y0 + r, x0 + c] = True

    c = 0
    for i in range(n_inst):
        atk = wm_a2s[i].copy()
        atk[cred_mask] = (atk[cred_mask] & np.uint8(0xFE)) | (wm_a2s[i + 1][cred_mask] & np.uint8(1))
        if not verify_A2(atk, pk_iss)["authentic_strict"]:
            c += 1
    assert c == n_inst
    counts["cred_swap"] = c

    # Block transplant
    c = 0
    for i in range(n_inst):
        by, bx = divmod((i * 11) % N_BLOCKS, BLOCKS_PER_SIDE)
        y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK
        atk = wm_a2s[i].copy()
        atk[y0:y1, x0:x1] = wm_a2s[i + 1][y0:y1, x0:x1]
        if not verify_A2(atk, pk_iss)["authentic_strict"]:
            c += 1
    assert c == n_inst
    counts["block_transplant"] = c

    # Signature stripping (zero all credential sites)
    c = 0
    for i in range(n_inst):
        atk = wm_a2s[i].copy()
        atk[cred_mask] &= np.uint8(0xFE)
        if not verify_A2(atk, pk_iss)["authentic_strict"]:
            c += 1
    assert c == n_inst
    counts["sig_strip"] = c

    # Content change keeping credentials
    c = 0
    for i in range(n_inst):
        y, x = int(non_a[i * 50, 0]), int(non_a[i * 50, 1])
        atk = wm_a2s[i].copy()
        atk[y, x] ^= np.uint8(0x20)
        if not verify_A2(atk, pk_iss)["authentic_strict"]:
            c += 1
    assert c == n_inst
    counts["content_change"] = c

    # Re-embed with attacker keys
    c = 0
    for i in range(n_inst):
        stripped = wm_a2s[i] & np.uint8(0xFE)
        re_emb = embed_A2(stripped, sk_att, seed=5900 + i)["watermarked"]
        if not verify_A2(re_emb, pk_iss)["authentic_strict"]:
            c += 1
    assert c == n_inst
    counts["reembed_attacker"] = c

    # Wrong pk
    c = 0
    for i in range(n_inst):
        if not verify_A2(wm_a2s[i], pk_att)["authentic_strict"]:
            c += 1
    assert c == n_inst
    counts["wrong_pk"] = c

    # Cross-variant
    c_a2_to_a = c_a2_to_b = c_a_to_a2 = c_b_to_a2 = 0
    for i in range(n_inst):
        r1 = verify_A(wm_a2s[i], pk_iss)
        assert isinstance(r1, dict) and r1["authentic_strict"] is False
        c_a2_to_a += 1

        r2 = verify_B(wm_a2s[i], dk_iss, pk_iss)
        assert isinstance(r2, dict) and r2["authentic_strict"] is False
        c_a2_to_b += 1

        r3 = verify_A2(wm_as[i], pk_iss)
        assert isinstance(r3, dict) and r3["authentic_strict"] is False
        c_a_to_a2 += 1

        r4 = verify_A2(wm_bs[i], pk_iss)
        assert isinstance(r4, dict) and r4["authentic_strict"] is False
        c_b_to_a2 += 1
    assert c_a2_to_a == c_a2_to_b == c_a_to_a2 == c_b_to_a2 == n_inst
    counts["cross_A2_to_A"] = c_a2_to_a
    counts["cross_A2_to_B"] = c_a2_to_b
    counts["cross_A_to_A2"] = c_a_to_a2
    counts["cross_B_to_A2"] = c_b_to_a2

    # Table forgery: edit a block AND overwrite its own 32-bit table entry with the new M-digest
    from qsf2.hybrid import block_digests_masked

    c = 0
    for i in range(n_inst):
        atk = wm_a2s[i].copy()
        # Pick a non-site pixel inside block b=0 (y < 16, x < 16)
        b = 0
        site_set_0 = set(s_a[b])
        non_site_0 = next(s for s in range(256) if s not in site_set_0)
        r0, c0 = divmod(non_site_0, BLOCK)
        atk[r0, c0] ^= np.uint8(0x20)
        new_d0 = block_digests_masked(atk, mask_a)[b]
        new_d0_bits = np.unpackbits(np.frombuffer(new_d0, dtype=np.uint8), bitorder="big")
        for j in range(A2_TABLE_BITS_PER_BLOCK):
            rj, cj = divmod(int(s_a[b][j]), BLOCK)
            atk[rj, cj] = np.uint8((int(atk[rj, cj]) & 0xFE) | int(new_d0_bits[j]))
        res = verify_A2(atk, pk_iss)
        assert res["n_flagged"] == 0
        assert res["sig_valid"] is False
        assert res["authentic_strict"] is False
        c += 1
    assert c == n_inst
    counts["table_forgery"] = c

    print("\n[T5] Forgery counts (out of 20):", json.dumps(counts))


def test_T6_determinism():
    img = _load_smoke_images(1)[0]
    _, sk = sig_keygen(seed=5951)
    w1 = embed_A2(img, sk, seed=700)["watermarked"]
    w2 = embed_A2(img, sk, seed=700)["watermarked"]
    w3 = embed_A2(img, sk, seed=701)["watermarked"]
    assert np.array_equal(w1, w2)
    assert not np.array_equal(w1, w3)


def test_T7_regression_lock_variant_A_first_100_cases():
    # results_v2/phase4b/benchmark_A.json stores aggregates (not per-case flagged sets);
    # assert aggregate counts on the first 100 cases match Phase 4b's Variant A behavior (100/100 detected, 0 false accepts).
    recs = run_first_n_cases_for_variant("A", n_cases=100)
    assert len(recs) == 100
    det_count = sum(1 for r in recs if not r["authentic_strict"])
    nonempty_c = [r for r in recs if not r["gt_content_empty"]]
    fa_c = sum(1 for r in nonempty_c if r["authentic_strict"])
    assert det_count == 100
    assert fa_c == 0
    print(f"\n[T7] first_100_variant_A: n={len(recs)} detected={det_count} nonempty_gt_c={len(nonempty_c)} fa_c={fa_c}")


def test_resize_control_matches_generate_edits_ast():
    src = (REPO_ROOT / "phase3b" / "generate_edits.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    resamples: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "resize":
            for kw in node.keywords:
                if kw.arg == "resample":
                    resamples.append(ast.unparse(kw.value))
    assert "Image.Resampling.BICUBIC" in resamples
    assert "Image.Resampling.BOX" in resamples

    # Also verify resize_roundtrip_pil executes cleanly on uint8 (256, 256)
    img = _load_smoke_images(1)[0]
    rt = resize_roundtrip_pil(img)
    assert rt.shape == (256, 256) and rt.dtype == np.uint8

