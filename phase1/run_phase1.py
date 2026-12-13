"""Phase 1 runner: crypto benchmarks, digest invariance, and permutation uniformity."""

from __future__ import annotations

import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chisquare

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_utils import write_json
from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    block_digests,
    block_payload_bits,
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
from verify_locked import verify_locked

PHASE1_DIR = REPO_ROOT / "results_v2" / "phase1"
MASTER_SEED = 100
TIMING_REPS = 100
DIGEST_TRIALS = 200
PERM_N = 16
PERM_TRIALS = 20000
WRONG_KEY_COUNT = 50


def _stats_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "sd_ms": float(np.std(arr, ddof=1)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def main() -> int:
    verified = verify_locked()
    print(f"[verify_locked] OK: {verified} hashes verified.")

    env_data = json.loads((REPO_ROOT / "results_v2" / "phase0" / "env.json").read_text(encoding="utf-8"))
    cpu_name = env_data.get("cpu", {}).get("name") or env_data.get("cpu", {}).get("processor")

    library_versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in [
            "kyber-py",
            "dilithium-py",
            "pycryptodome",
            "cryptography",
            "numpy",
            "scipy",
            "qiskit",
            "qiskit-aer",
        ]
    }

    # Sizes check (seeded)
    ek_size_seed = 1000
    enc_size_seed = 1001
    pk_size_seed = 1002
    sig_size_seed = 1003
    ek0, dk0 = kem_keygen(seed=ek_size_seed)
    ct0, k0 = kem_encaps(ek0, seed=enc_size_seed)
    k0_dec = kem_decaps(dk0, ct0)
    assert k0_dec == k0

    pk0, sk0 = sig_keygen(seed=pk_size_seed)
    msg0 = b"QStegoForge-v2-phase1-size-check"
    sig0 = sig_sign(sk0, msg0, seed=sig_size_seed)
    assert sig_verify(pk0, msg0, sig0) is True

    ml_kem_sizes = {
        "ek_bytes": len(ek0),
        "dk_bytes": len(dk0),
        "ct_bytes": len(ct0),
        "K_bytes": len(k0),
    }
    ml_dsa_sizes = {
        "pk_bytes": len(pk0),
        "sk_bytes": len(sk0),
        "signature_bytes": len(sig0),
    }
    print(f"[sizes] ML-KEM-512={ml_kem_sizes}")
    print(f"[sizes] ML-DSA-44={ml_dsa_sizes}")

    # Timings over 100 repetitions (seeded)
    t_kem_kg, t_kem_enc, t_kem_dec = [], [], []
    t_sig_kg, t_sig_sign, t_sig_ver = [], [], []

    for i in range(TIMING_REPS):
        s_kg = 2000 + i
        s_enc = 3000 + i
        s_skg = 4000 + i
        s_ssig = 5000 + i

        t0 = time.perf_counter()
        ek_i, dk_i = kem_keygen(seed=s_kg)
        t1 = time.perf_counter()
        t_kem_kg.append((t1 - t0) * 1000.0)

        t0 = time.perf_counter()
        ct_i, k_i = kem_encaps(ek_i, seed=s_enc)
        t1 = time.perf_counter()
        t_kem_enc.append((t1 - t0) * 1000.0)

        t0 = time.perf_counter()
        k_dec_i = kem_decaps(dk_i, ct_i)
        t1 = time.perf_counter()
        assert k_dec_i == k_i
        t_kem_dec.append((t1 - t0) * 1000.0)

        t0 = time.perf_counter()
        pk_i, sk_i = sig_keygen(seed=s_skg)
        t1 = time.perf_counter()
        t_sig_kg.append((t1 - t0) * 1000.0)

        msg_i = f"QSF2-timing-{i}".encode("utf-8")
        t0 = time.perf_counter()
        sig_i = sig_sign(sk_i, msg_i, seed=s_ssig)
        t1 = time.perf_counter()
        t_sig_sign.append((t1 - t0) * 1000.0)

        t0 = time.perf_counter()
        ok_i = sig_verify(pk_i, msg_i, sig_i)
        t1 = time.perf_counter()
        assert ok_i is True
        t_sig_ver.append((t1 - t0) * 1000.0)

    timings_ms = {
        "cpu_name": cpu_name,
        "repetitions": TIMING_REPS,
        "kem_keygen": _stats_ms(t_kem_kg),
        "kem_encaps": _stats_ms(t_kem_enc),
        "kem_decaps": _stats_ms(t_kem_dec),
        "sig_keygen": _stats_ms(t_sig_kg),
        "sig_sign": _stats_ms(t_sig_sign),
        "sig_verify": _stats_ms(t_sig_ver),
    }
    print(
        "[timings_ms] "
        + ", ".join(
            f"{k}={timings_ms[k]['mean_ms']:.3f}+/-{timings_ms[k]['sd_ms']:.3f}"
            for k in ["kem_keygen", "kem_encaps", "kem_decaps", "sig_keygen", "sig_sign", "sig_verify"]
        )
    )

    # Digest invariance over 200 random images
    digest_seed = 12345
    rng = np.random.default_rng(digest_seed)
    lsb_global_unchanged = 0
    lsb_all_blocks_unchanged = 0
    msb_global_changed = 0
    msb_target_block_changed = 0
    msb_other_blocks_unchanged = 0

    for _ in range(DIGEST_TRIALS):
        img = rng.integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
        g0 = global_digest(img)
        b0 = block_digests(img)

        img_lsb = img.copy()
        n_flips = int(rng.integers(1, 200))
        ys = rng.integers(0, IMG, size=n_flips)
        xs = rng.integers(0, IMG, size=n_flips)
        img_lsb[ys, xs] ^= np.uint8(0x01)
        if global_digest(img_lsb) == g0:
            lsb_global_unchanged += 1
        if block_digests(img_lsb) == b0:
            lsb_all_blocks_unchanged += 1

        img_hi = img.copy()
        py = int(rng.integers(0, IMG))
        px = int(rng.integers(0, IMG))
        bit_idx = int(rng.integers(1, 8))
        img_hi[py, px] ^= np.uint8(1 << bit_idx)
        target_block = (py // BLOCK) * (IMG // BLOCK) + (px // BLOCK)
        g1 = global_digest(img_hi)
        b1 = block_digests(img_hi)
        if g1 != g0:
            msb_global_changed += 1
        if b1[target_block] != b0[target_block]:
            msb_target_block_changed += 1
        if all(b1[idx] == b0[idx] for idx in range(N_BLOCKS) if idx != target_block):
            msb_other_blocks_unchanged += 1

    digest_invariance = {
        "seed": digest_seed,
        "trials": DIGEST_TRIALS,
        "lsb_global_unchanged": lsb_global_unchanged,
        "lsb_all_blocks_unchanged": lsb_all_blocks_unchanged,
        "msb_global_changed": msb_global_changed,
        "msb_target_block_changed": msb_target_block_changed,
        "msb_other_blocks_unchanged": msb_other_blocks_unchanged,
    }
    print(f"[digest_invariance] {digest_invariance}")

    # Wrong-key payload decryption accuracy (50 wrong keys)
    wk_img_seed = 54321
    wk_rng = np.random.default_rng(wk_img_seed)
    wk_img = wk_rng.integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    bits = block_payload_bits(wk_img)
    ek_wk, _ = kem_keygen(seed=42)
    _, k_right = kem_encaps(ek_wk, seed=43)
    ct_bits = encrypt_payload(bits, k_right)
    wrong_seeds = list(range(1000, 1000 + WRONG_KEY_COUNT))
    wrong_accs = []
    for ws in wrong_seeds:
        _, k_w = kem_encaps(ek_wk, seed=ws)
        wrong_accs.append(float(np.mean(decrypt_payload(ct_bits, k_w) == bits)))
    wrong_key_report = {
        "image_seed": wk_img_seed,
        "ek_seed": 42,
        "right_encaps_seed": 43,
        "wrong_encaps_seeds": wrong_seeds,
        "n_wrong_keys": WRONG_KEY_COUNT,
        "mean_bit_accuracy": float(np.mean(wrong_accs)),
        "sd_bit_accuracy": float(np.std(wrong_accs, ddof=1)),
    }
    print(f"[wrong_key] mean_bit_accuracy={wrong_key_report['mean_bit_accuracy']:.6f}")

    # Permutation uniformity: n=16, 20000 permutations with different labels
    perm_ek_seed = 6000
    perm_enc_seed = 6001
    ek_p, _ = kem_keygen(seed=perm_ek_seed)
    _, k_perm = kem_encaps(ek_p, seed=perm_enc_seed)
    pos_counts = [0] * PERM_N
    for i in range(PERM_TRIALS):
        label = b"perm-unif-" + i.to_bytes(4, "big")
        perm = keyed_permutation(k_perm, label, PERM_N)
        pos_of_zero = perm.index(0)
        pos_counts[pos_of_zero] += 1

    expected_count = PERM_TRIALS / PERM_N
    chi2_stat, p_val = chisquare(pos_counts, f_exp=[expected_count] * PERM_N)
    permutation_uniformity = {
        "n": PERM_N,
        "trials": PERM_TRIALS,
        "ek_seed": perm_ek_seed,
        "encaps_seed": perm_enc_seed,
        "expected_count_per_position": expected_count,
        "element_0_position_counts": pos_counts,
        "chi2_statistic": float(chi2_stat),
        "p_value": float(p_val),
    }
    print(
        f"[permutation_uniformity] n={PERM_N}, trials={PERM_TRIALS}, "
        f"chi2={chi2_stat:.4f}, p={p_val:.6f}, counts={pos_counts}"
    )

    report = {
        "library_versions": library_versions,
        "seeding_mechanism": (
            "qsf2.crypto uses ML_KEM_512.key_derive, ML_KEM_512._encaps_internal, "
            "ML_DSA_44.key_derive, and ML_DSA_44._sign_internal with SHAKE-256-derived "
            "tokens when an integer seed is supplied, without mutating process-wide "
            "set_drbg_seed state; OS randomness is used when seed=None."
        ),
        "seeds": {
            "master_seed": MASTER_SEED,
            "size_check": {
                "kem_keygen": ek_size_seed,
                "kem_encaps": enc_size_seed,
                "sig_keygen": pk_size_seed,
                "sig_sign": sig_size_seed,
            },
            "timing_kem_keygen_range": [2000, 2000 + TIMING_REPS - 1],
            "timing_kem_encaps_range": [3000, 3000 + TIMING_REPS - 1],
            "timing_sig_keygen_range": [4000, 4000 + TIMING_REPS - 1],
            "timing_sig_sign_range": [5000, 5000 + TIMING_REPS - 1],
            "digest_invariance_rng_seed": digest_seed,
            "wrong_key_decryption": {
                "image_seed": wk_img_seed,
                "ek_seed": 42,
                "right_encaps_seed": 43,
                "wrong_encaps_seeds_range": [1000, 1000 + WRONG_KEY_COUNT - 1],
            },
            "permutation_uniformity": {
                "ek_seed": perm_ek_seed,
                "encaps_seed": perm_enc_seed,
            },
        },
        "ml_kem_512_sizes": ml_kem_sizes,
        "ml_dsa_44_sizes": ml_dsa_sizes,
        "timings_ms": timings_ms,
        "digest_invariance": digest_invariance,
        "wrong_key_decryption": wrong_key_report,
        "permutation_uniformity": permutation_uniformity,
    }

    write_json(
        PHASE1_DIR / "crypto_report.json",
        report,
        overwrite=False,
        seed=MASTER_SEED,
        mode="phase1",
    )
    print(f"[phase1] Wrote {PHASE1_DIR / 'crypto_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
