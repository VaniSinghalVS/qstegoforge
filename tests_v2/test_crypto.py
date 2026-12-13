"""Unit tests for qsf2.crypto (Phase 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    PAYLOAD_BITS_PER_BLOCK,
    block_digests,
    block_payload_bits,
    block_sites,
    canonical,
    decrypt_payload,
    encrypt_payload,
    global_digest,
    kem_decaps,
    kem_encaps,
    kem_keygen,
    keyed_permutation,
    sig_keygen,
    sig_sign,
    sig_verify,
)


def test_ml_kem_roundtrip_and_negative_cases():
    ek, dk = kem_keygen(seed=101)
    ct, k_enc = kem_encaps(ek, seed=202)
    k_dec = kem_decaps(dk, ct)
    assert k_dec == k_enc
    assert len(k_enc) == 32

    # Wrong ciphertext (flip a byte)
    bad_ct = bytearray(ct)
    bad_ct[0] ^= 0xFF
    k_bad_ct = kem_decaps(dk, bytes(bad_ct))
    assert k_bad_ct != k_enc

    # Wrong key
    _, dk_other = kem_keygen(seed=102)
    k_wrong_key = kem_decaps(dk_other, ct)
    assert k_wrong_key != k_enc


def test_ml_dsa_sign_verify_and_negative_cases():
    pk, sk = sig_keygen(seed=301)
    msg = b"QStegoForge-v2-manifest-message"
    sig = sig_sign(sk, msg, seed=401)
    assert sig_verify(pk, msg, sig) is True

    # Modified message
    assert sig_verify(pk, b"QStegoForge-v2-manifest-messagf", sig) is False

    # Wrong key
    pk_other, _ = sig_keygen(seed=302)
    assert sig_verify(pk_other, msg, sig) is False

    # Modified signature
    bad_sig = bytearray(sig)
    bad_sig[10] ^= 0x01
    assert sig_verify(pk, msg, bytes(bad_sig)) is False


def test_deterministic_seeding():
    ek1, dk1 = kem_keygen(seed=777)
    ek2, dk2 = kem_keygen(seed=777)
    ek3, dk3 = kem_keygen(seed=778)
    assert ek1 == ek2 and dk1 == dk2
    assert ek1 != ek3 and dk1 != dk3

    ct1, k1 = kem_encaps(ek1, seed=888)
    ct2, k2 = kem_encaps(ek1, seed=888)
    ct3, k3 = kem_encaps(ek1, seed=889)
    assert ct1 == ct2 and k1 == k2
    assert ct1 != ct3 and k1 != k3

    pk1, sk1 = sig_keygen(seed=999)
    pk2, sk2 = sig_keygen(seed=999)
    pk3, sk3 = sig_keygen(seed=1000)
    assert pk1 == pk2 and sk1 == sk2
    assert pk1 != pk3 and sk1 != sk3

    msg = b"seed-determinism-check"
    s1 = sig_sign(sk1, msg, seed=555)
    s2 = sig_sign(sk1, msg, seed=555)
    s3 = sig_sign(sk1, msg, seed=556)
    assert s1 == s2
    assert s1 != s3


def test_digest_invariance_and_localization_200_images():
    rng = np.random.default_rng(12345)
    for _ in range(200):
        img = rng.integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
        g0 = global_digest(img)
        b0 = block_digests(img)
        assert len(g0) == 32
        assert len(b0) == N_BLOCKS
        assert all(len(d) == 4 for d in b0)

        # Flip bit 0 of random pixels -> digests must remain unchanged
        img_lsb = img.copy()
        n_flips = int(rng.integers(1, 200))
        ys = rng.integers(0, IMG, size=n_flips)
        xs = rng.integers(0, IMG, size=n_flips)
        img_lsb[ys, xs] ^= np.uint8(0x01)
        assert global_digest(img_lsb) == g0
        assert block_digests(img_lsb) == b0

        # Flip one bit in bits 1..7 of one pixel -> only global + containing block change
        img_hi = img.copy()
        py = int(rng.integers(0, IMG))
        px = int(rng.integers(0, IMG))
        bit_idx = int(rng.integers(1, 8))
        img_hi[py, px] ^= np.uint8(1 << bit_idx)

        target_block = (py // BLOCK) * (IMG // BLOCK) + (px // BLOCK)
        g1 = global_digest(img_hi)
        b1 = block_digests(img_hi)
        assert g1 != g0
        for blk_idx in range(N_BLOCKS):
            if blk_idx == target_block:
                assert b1[blk_idx] != b0[blk_idx]
            else:
                assert b1[blk_idx] == b0[blk_idx]


def test_encrypt_decrypt_and_wrong_key_accuracy():
    rng = np.random.default_rng(54321)
    img = rng.integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    bits = block_payload_bits(img)
    assert bits.shape == (N_BLOCKS, PAYLOAD_BITS_PER_BLOCK)
    assert bits.dtype == np.uint8

    ek, _ = kem_keygen(seed=42)
    _, k_right = kem_encaps(ek, seed=43)
    ct_bits = encrypt_payload(bits, k_right)
    rec_bits = decrypt_payload(ct_bits, k_right)
    np.testing.assert_array_equal(rec_bits, bits)

    accs = []
    for wrong_seed in range(1000, 1050):
        _, k_wrong = kem_encaps(ek, seed=wrong_seed)
        wrong_dec = decrypt_payload(ct_bits, k_wrong)
        accs.append(float(np.mean(wrong_dec == bits)))
    mean_acc = float(np.mean(accs))
    print(f"\n[wrong_key_accuracy] mean over 50 wrong keys = {mean_acc:.6f}")


def test_block_sites_properties():
    ek, _ = kem_keygen(seed=11)
    _, k1 = kem_encaps(ek, seed=12)
    _, k2 = kem_encaps(ek, seed=13)

    s1_b0 = block_sites(k1, 0)
    s1_b0_again = block_sites(k1, 0)
    assert s1_b0 == s1_b0_again
    assert len(s1_b0) == 33
    assert len(set(s1_b0)) == 33
    assert all(0 <= off < 256 for off in s1_b0)

    s2_b0 = block_sites(k2, 0)
    s1_b1 = block_sites(k1, 1)
    assert s1_b0 != s2_b0
    assert s1_b0 != s1_b1


def test_keyed_permutation_several_n():
    ek, _ = kem_keygen(seed=21)
    _, k = kem_encaps(ek, seed=22)
    for n in [0, 1, 2, 7, 16, 33, 256, 512]:
        perm = keyed_permutation(k, f"test-n-{n}".encode("utf-8"), n)
        assert len(perm) == n
        assert sorted(perm) == list(range(n))


def test_block_sites_all_blocks_5_keys_overlap():
    ek, _ = kem_keygen(seed=3001)
    keys = [kem_encaps(ek, seed=3100 + i)[1] for i in range(5)]

    all_sites = {}
    for k_idx, k in enumerate(keys):
        for b in range(N_BLOCKS):
            sites = block_sites(k, b)
            sites_repeat = block_sites(k, b)
            assert sites == sites_repeat
            assert len(sites) == PAYLOAD_BITS_PER_BLOCK
            assert len(set(sites)) == PAYLOAD_BITS_PER_BLOCK
            by, bx = divmod(b, IMG // BLOCK)
            for off in sites:
                assert 0 <= off < BLOCK * BLOCK
                r, c = divmod(off, BLOCK)
                gy, gx = by * BLOCK + r, bx * BLOCK + c
                assert by * BLOCK <= gy < (by + 1) * BLOCK
                assert bx * BLOCK <= gx < (bx + 1) * BLOCK
            all_sites[(k_idx, b)] = set(sites)

    overlaps = []
    for b in range(N_BLOCKS):
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                assert all_sites[(i, b)] != all_sites[(j, b)]
                overlaps.append(len(all_sites[(i, b)] & all_sites[(j, b)]))
    mean_overlap = float(np.mean(overlaps))
    print(f"\n[2a_block_sites] mean pairwise overlap across 256 blocks x 10 key-pairs = {mean_overlap:.4f}")


def test_block_payload_bits_layout_and_global_reconstruction():
    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    g_digest = global_digest(img)
    b_digests = block_digests(img)
    payload = block_payload_bits(img)

    assert payload.shape == (N_BLOCKS, PAYLOAD_BITS_PER_BLOCK)
    assert payload.dtype == np.uint8

    g_bits_reconstructed = []
    for b in range(N_BLOCKS):
        expected_sub = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        np.testing.assert_array_equal(payload[b, :32], expected_sub)
        g_bits_reconstructed.append(int(payload[b, 32]))

    reconstructed_bytes = np.packbits(
        np.asarray(g_bits_reconstructed, dtype=np.uint8), bitorder="big"
    ).tobytes()
    assert reconstructed_bytes == g_digest


def test_encrypt_decrypt_all_blocks_and_distinct_block_ciphertexts():
    img = np.zeros((IMG, IMG), dtype=np.uint8)
    bits = block_payload_bits(img)
    # Also test identical plaintext rows across blocks under same key
    same_rows = np.tile(bits[0:1], (N_BLOCKS, 1))

    ek, _ = kem_keygen(seed=4001)
    _, k = kem_encaps(ek, seed=4002)

    enc_bits = encrypt_payload(bits, k)
    dec_bits = decrypt_payload(enc_bits, k)
    np.testing.assert_array_equal(dec_bits, bits)

    enc_same = encrypt_payload(same_rows, k)
    for b in range(1, N_BLOCKS):
        assert not np.array_equal(enc_same[0], enc_same[b])


def test_keystream_fresh_encapsulation_independence():
    from PIL import Image

    with Image.open(REPO_ROOT / "datasets" / "celeba" / "001.png") as im1:
        img1 = np.asarray(im1.convert("L"), dtype=np.uint8)
    with Image.open(REPO_ROOT / "datasets" / "coco" / "001.png") as im2:
        img2 = np.asarray(im2.convert("L"), dtype=np.uint8)
    assert img1.shape == (IMG, IMG) and img2.shape == (IMG, IMG)

    bits1 = block_payload_bits(img1)
    bits2 = block_payload_bits(img2)

    ek, _ = kem_keygen(seed=5001)
    # Fresh encapsulations using OS randomness (seed=None)
    ct1, k1 = kem_encaps(ek, seed=None)
    ct2, k2 = kem_encaps(ek, seed=None)
    assert ct1 != ct2 and k1 != k2

    ks1 = encrypt_payload(np.zeros_like(bits1), k1)
    ks2 = encrypt_payload(np.zeros_like(bits2), k2)
    agreement = float(np.mean(ks1 == ks2))
    print(f"\n[2d_keystream_independence] bit agreement between fresh encapsulations = {agreement:.6f}")


def test_permutation_uniformity_n4_24000_trials():
    from collections import Counter
    import itertools
    from scipy.stats import chisquare

    ek, _ = kem_keygen(seed=6001)
    _, k = kem_encaps(ek, seed=6002)

    counts = Counter()
    trials = 24000
    for i in range(trials):
        perm = tuple(keyed_permutation(k, b"n4-unif-" + i.to_bytes(4, "big"), 4))
        counts[perm] += 1

    all_perms = list(itertools.permutations(range(4)))
    obs = [counts[p] for p in all_perms]
    chi2_stat, p_val = chisquare(obs, f_exp=[trials / 24.0] * 24)
    print(f"\n[2e_perm_n4] trials={trials}, chi2={chi2_stat:.4f}, p={p_val:.6f}")
    assert len(obs) == 24
    assert sum(obs) == trials


def test_negative_tamper_single_bit_kem_and_dsa():
    ek, dk = kem_keygen(seed=7001)
    ct, k_orig = kem_encaps(ek, seed=7002)
    bad_ct = bytearray(ct)
    bad_ct[len(bad_ct) // 2] ^= 0x01  # flip exactly 1 bit
    assert kem_decaps(dk, bytes(bad_ct)) != k_orig

    pk, sk = sig_keygen(seed=7003)
    pk_other, _ = sig_keygen(seed=7004)
    msg = b"QSF2-negative-test-message"
    sig = sig_sign(sk, msg, seed=7005)
    assert sig_verify(pk, msg, sig) is True
    assert sig_verify(pk, b"QSF2-negative-test-messagd", sig) is False
    bad_sig = bytearray(sig)
    bad_sig[0] ^= 0x01
    assert sig_verify(pk, msg, bytes(bad_sig)) is False
    assert sig_verify(pk_other, msg, sig) is False


def test_nist_acvp_vectors_ml_kem_512_and_ml_dsa_44():
    import json
    from dilithium_py.ml_dsa import ML_DSA_44
    from kyber_py.ml_kem import ML_KEM_512

    base = REPO_ROOT / "liboqs" / "tests" / "ACVP_Vectors"

    kg = json.loads((base / "ML-KEM-keyGen-FIPS203/internalProjection.json").read_text(encoding="utf-8"))
    kg_g = [g for g in kg["testGroups"] if g["parameterSet"] == "ML-KEM-512"][0]
    for tc in kg_g["tests"]:
        ek, dk = ML_KEM_512.key_derive(bytes.fromhex(tc["d"]) + bytes.fromhex(tc["z"]))
        assert ek.hex() == tc["ek"].lower()
        assert dk.hex() == tc["dk"].lower()

    ed = json.loads((base / "ML-KEM-encapDecap-FIPS203/internalProjection.json").read_text(encoding="utf-8"))
    enc_g = [g for g in ed["testGroups"] if g["parameterSet"] == "ML-KEM-512" and g["function"] == "encapsulation"][0]
    for tc in enc_g["tests"]:
        k, c = ML_KEM_512._encaps_internal(bytes.fromhex(tc["ek"]), bytes.fromhex(tc["m"]))
        assert k.hex() == tc["k"].lower()
        assert c.hex() == tc["c"].lower()

    dec_g = [g for g in ed["testGroups"] if g["parameterSet"] == "ML-KEM-512" and g["function"] == "decapsulation"][0]
    for tc in dec_g["tests"]:
        k = ML_KEM_512.decaps(bytes.fromhex(tc["dk"]), bytes.fromhex(tc["c"]))
        assert k.hex() == tc["k"].lower()

    dkg = json.loads((base / "ML-DSA-keyGen-FIPS204/internalProjection.json").read_text(encoding="utf-8"))
    dkg_g = [g for g in dkg["testGroups"] if g["parameterSet"] == "ML-DSA-44"][0]
    for tc in dkg_g["tests"]:
        pk, sk = ML_DSA_44.key_derive(bytes.fromhex(tc["seed"]))
        assert pk.hex() == tc["pk"].lower()
        assert sk.hex() == tc["sk"].lower()

    dsg = json.loads((base / "ML-DSA-sigGen-FIPS204/internalProjection.json").read_text(encoding="utf-8"))
    dsg_g = [
        g
        for g in dsg["testGroups"]
        if g["parameterSet"] == "ML-DSA-44"
        and g["signatureInterface"] == "external"
        and g["preHash"] == "pure"
        and g["deterministic"] is True
    ][0]
    for tc in dsg_g["tests"]:
        sig = ML_DSA_44.sign(
            bytes.fromhex(tc["sk"]),
            bytes.fromhex(tc["message"]),
            ctx=bytes.fromhex(tc.get("context", "")),
            deterministic=True,
        )
        assert sig.hex() == tc["signature"].lower()

    dsv = json.loads((base / "ML-DSA-sigVer-FIPS204/internalProjection.json").read_text(encoding="utf-8"))
    dsv_g = [
        g
        for g in dsv["testGroups"]
        if g["parameterSet"] == "ML-DSA-44"
        and g["signatureInterface"] == "external"
        and g["preHash"] == "pure"
    ][0]
    for tc in dsv_g["tests"]:
        ok = ML_DSA_44.verify(
            bytes.fromhex(tc["pk"]),
            bytes.fromhex(tc["message"]),
            bytes.fromhex(tc["signature"]),
            ctx=bytes.fromhex(tc.get("context", "")),
        )
        assert ok is tc["testPassed"]


def test_crypto_shape_and_dtype_validation():
    import pytest

    rgb = np.zeros((IMG, IMG, 3), dtype=np.uint8)
    small = np.zeros((64, 64), dtype=np.uint8)
    f32 = np.zeros((IMG, IMG), dtype=np.float32)
    i32 = np.zeros((IMG, IMG), dtype=np.int32)

    for fn in [canonical, global_digest, block_digests, block_payload_bits]:
        with pytest.raises(ValueError):
            fn(rgb)
        with pytest.raises(TypeError):
            fn(f32)
        with pytest.raises(TypeError):
            fn(i32)

    for fn in [block_digests, block_payload_bits]:
        with pytest.raises(ValueError):
            fn(small)


