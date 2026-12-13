"""Tests for Phase 5a generic signers, classical baselines (W1-W3), and attack suite."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase5a.run_attacks import (
    attack_collage,
    attack_cross_pos_transplant,
    attack_key_compromise_forgery,
    attack_keyless_reembed,
    attack_same_pos_transplant,
)
from qsf2.baselines import (
    SIGNER_SPECS,
    embed_W1,
    embed_W2,
    embed_W3,
    embed_generic,
    public_sites_per_block,
    signer_keygen,
    signer_n_sites,
    verify_W1,
    verify_W2,
    verify_W3,
    verify_generic,
)
from qsf2.crypto import BLOCK, IMG, N_BLOCKS, SUBDIGEST_BITS, kem_keygen, sig_keygen
from qsf2.hybrid import BLOCKS_PER_SIDE, _sites_to_mask, embed_B
from qsf2.hybrid_a2 import embed_A2


def _load_images(n: int = 5) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return [
        np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8)
        for e in manifest["entries"][:n]
    ]


def test_regression_lock_ml_dsa_44_matches_embed_A2():
    imgs = _load_images(5)
    _, sk = sig_keygen(seed=6301)
    for i, img in enumerate(imgs):
        seed_i = 6310 + i
        r_a2 = embed_A2(img, sk, seed=seed_i)
        r_gen = embed_generic(img, "ml-dsa-44", sk, seed=seed_i)
        assert np.array_equal(r_gen["watermarked"], r_a2["watermarked"])
        assert r_gen["info"]["bits_used"] == r_a2["info"]["bits_used"]
        assert r_gen["info"]["sites_total"] == r_a2["info"]["sites_total"]


def test_signer_key_and_sig_sizes():
    sizes_out: dict[str, dict[str, int]] = {}
    for name, spec in SIGNER_SPECS.items():
        pk, sk = signer_keygen(name, seed=6400 + spec["variant_id"])
        assert len(pk) == spec["pk_bytes"]
        assert len(sk) == spec["sk_bytes"]
        sizes_out[name] = {
            "pk_bytes": len(pk),
            "sk_bytes": len(sk),
            "sig_bytes": spec["sig_bytes"],
            "sites_per_block": signer_n_sites(name),
        }
    print("\n[SIZES]", json.dumps(sizes_out))


def test_clean_roundtrip_all_signers_and_w1_w2_w3():
    img = _load_images(1)[0]
    key = hashlib.sha3_256(b"test-hmac-key").digest()

    for name in SIGNER_SPECS:
        pk, sk = signer_keygen(name, seed=6500)
        wm = embed_generic(img, name, sk, seed=6501)["watermarked"]
        vr = verify_generic(wm, name, pk)
        assert vr["authentic_strict"] is True
        assert vr["sig_valid"] is True
        assert vr["framing_ok"] is True
        assert vr["n_flagged"] == 0

    for emb, ver in ((embed_W1, verify_W1), (embed_W2, verify_W2), (embed_W3, verify_W3)):
        wm = emb(img, key, seed=6502)["watermarked"]
        vr = ver(wm, key)
        assert vr["authentic_strict"] is True
        assert vr["framing_ok"] is True
        assert vr["n_flagged"] == 0


def test_non_site_lsb_flips_100_all_signers_and_w1_w2_w3():
    img = _load_images(1)[0]
    key = hashlib.sha3_256(b"test-hmac-non-site").digest()
    rng = np.random.default_rng(6600)

    for name in SIGNER_SPECS:
        pk, sk = signer_keygen(name, seed=6601)
        wm = embed_generic(img, name, sk, seed=6602)["watermarked"]
        mask = _sites_to_mask(public_sites_per_block(signer_n_sites(name)))
        non_sites = np.argwhere(~mask)
        for idx in rng.choice(len(non_sites), size=100, replace=False):
            y, x = int(non_sites[idx, 0]), int(non_sites[idx, 1])
            expected_b = (y // BLOCK) * BLOCKS_PER_SIDE + (x // BLOCK)
            atk = wm.copy()
            atk[y, x] ^= np.uint8(1)
            vr = verify_generic(atk, name, pk)
            assert vr["authentic_strict"] is False
            assert vr["flagged_blocks"] == [expected_b]

    for mode, emb, ver, n_sites in (
        ("W1", embed_W1, verify_W1, 32),
        ("W2", embed_W2, verify_W2, 32),
        ("W3", embed_W3, verify_W3, 33),
    ):
        wm = emb(img, key, seed=6603)["watermarked"]
        mask = _sites_to_mask(public_sites_per_block(n_sites))
        non_sites = np.argwhere(~mask)
        for idx in rng.choice(len(non_sites), size=100, replace=False):
            y, x = int(non_sites[idx, 0]), int(non_sites[idx, 1])
            expected_b = (y // BLOCK) * BLOCKS_PER_SIDE + (x // BLOCK)
            atk = wm.copy()
            atk[y, x] ^= np.uint8(1)
            vr = ver(atk, key)
            assert vr["authentic_strict"] is False
            assert vr["flagged_blocks"] == [expected_b], f"{mode} failed on non-site flip"


def test_own_tag_site_flips_flag_exact_own_block():
    img = _load_images(1)[0]
    key = hashlib.sha3_256(b"test-hmac-tag-site").digest()
    rng = np.random.default_rng(6700)
    sites_32 = public_sites_per_block(32)

    for name in SIGNER_SPECS:
        pk, sk = signer_keygen(name, seed=6701)
        wm = embed_generic(img, name, sk, seed=6702)["watermarked"]
        for b in rng.choice(N_BLOCKS, size=20, replace=False):
            j = int(rng.integers(0, SUBDIGEST_BITS))
            by, bx = divmod(int(b), BLOCKS_PER_SIDE)
            r, c = divmod(int(sites_32[int(b)][j]), BLOCK)
            atk = wm.copy()
            atk[by * BLOCK + r, bx * BLOCK + c] ^= np.uint8(1)
            vr = verify_generic(atk, name, pk)
            assert vr["authentic_strict"] is False
            assert vr["flagged_blocks"] == [int(b)]

    for emb, ver in ((embed_W1, verify_W1), (embed_W2, verify_W2), (embed_W3, verify_W3)):
        wm = emb(img, key, seed=6703)["watermarked"]
        for b in rng.choice(N_BLOCKS, size=20, replace=False):
            j = int(rng.integers(0, SUBDIGEST_BITS))
            by, bx = divmod(int(b), BLOCKS_PER_SIDE)
            r, c = divmod(int(sites_32[int(b)][j]), BLOCK)
            atk = wm.copy()
            atk[by * BLOCK + r, bx * BLOCK + c] ^= np.uint8(1)
            vr = ver(atk, key)
            assert vr["authentic_strict"] is False
            assert vr["flagged_blocks"] == [int(b)]


def test_seeded_determinism():
    img = _load_images(1)[0]
    key = hashlib.sha3_256(b"test-det").digest()
    for name in SIGNER_SPECS:
        _, sk = signer_keygen(name, seed=6800)
        w1 = embed_generic(img, name, sk, seed=10)["watermarked"]
        w2 = embed_generic(img, name, sk, seed=10)["watermarked"]
        assert np.array_equal(w1, w2)
    w3a = embed_W3(img, key, seed=10)["watermarked"]
    w3b = embed_W3(img, key, seed=10)["watermarked"]
    w3c = embed_W3(img, key, seed=11)["watermarked"]
    assert np.array_equal(w3a, w3b)
    assert not np.array_equal(w3a, w3c)


def test_attack_pixel_locality_and_no_secret_leak():
    imgs = _load_images(3)
    key = hashlib.sha3_256(b"real-key").digest()
    att_key = hashlib.sha3_256(b"att-key").digest()
    ek, dk = kem_keygen(seed=6900)
    pk, sk = sig_keygen(seed=6901)

    wm0 = embed_W2(imgs[0], key, seed=1)["watermarked"]
    wm1 = embed_W2(imgs[1], key, seed=2)["watermarked"]
    wm2 = embed_W2(imgs[2], key, seed=3)["watermarked"]

    b = 19  # row 1, col 3 -> y in [16,32), x in [48,64)
    by, bx = divmod(b, BLOCKS_PER_SIDE)
    block_mask = np.zeros((IMG, IMG), dtype=bool)
    block_mask[by * BLOCK : (by + 1) * BLOCK, bx * BLOCK : (bx + 1) * BLOCK] = True

    sp = attack_same_pos_transplant(wm0, wm1, b)
    assert sp.shape == (IMG, IMG) and sp.dtype == np.uint8
    assert np.array_equal(sp[~block_mask], wm0[~block_mask])

    cp = attack_cross_pos_transplant(wm0, wm1, b, b_src=50)
    assert cp.shape == (IMG, IMG) and cp.dtype == np.uint8
    assert np.array_equal(cp[~block_mask], wm0[~block_mask])

    col = attack_collage([wm0, wm1, wm2], np.random.default_rng(12))
    assert col.shape == (IMG, IMG) and col.dtype == np.uint8

    re = attack_keyless_reembed(wm0, "W2", {"hmac_key": att_key}, seed=9)
    assert re.shape == (IMG, IMG) and re.dtype == np.uint8

    kc_w = attack_key_compromise_forgery(wm0, "W2", {"hmac_key": key}, b)
    assert kc_w.shape == (IMG, IMG) and kc_w.dtype == np.uint8
    assert np.array_equal(kc_w[~block_mask], wm0[~block_mask])

    wm_b = embed_B(imgs[0], ek, sk, seed=5)["watermarked"]
    kc_b = attack_key_compromise_forgery(wm_b, "B", {"kem_dk": dk, "sig_pk": pk}, b)
    assert kc_b.shape == (IMG, IMG) and kc_b.dtype == np.uint8

    # Confirm non-compromise attack functions do not accept or read verification secrets
    for fn in (attack_same_pos_transplant, attack_cross_pos_transplant, attack_collage, attack_keyless_reembed):
        sig = inspect.signature(fn)
        param_names = set(sig.parameters.keys())
        assert param_names.isdisjoint({"key", "dk", "kem_dk", "pk", "sig_pk", "real_secrets", "compromised_verifier_secret"})
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert names.isdisjoint({"real_secrets", "real_hmac", "real_dk", "real_pk"})

