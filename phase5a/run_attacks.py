"""Phase 5a Part 3: Attack suite (100 trials/scheme/attack) for W1, W2, W3, A2, and B."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from qsf2.baselines import (
    _w_tag,
    embed_W1,
    embed_W2,
    embed_W3,
    public_sites_per_block,
    verify_W1,
    verify_W2,
    verify_W3,
)
from qsf2.crypto import BLOCK, IMG, N_BLOCKS, SUBDIGEST_BITS, encrypt_payload, kem_decaps, kem_keygen, sig_keygen
from qsf2.hybrid import (
    B_PAYLOAD_SITES_PER_BLOCK,
    CT_BYTES,
    FRAMING_BITS,
    _read_site_bits,
    _sites_to_mask,
    _write_site_bits,
    block_payload_bits_masked,
    embed_B,
    mask_canonical,
    sites_B_credential,
    sites_B_payload,
    verify_B,
)
from qsf2.hybrid_a2 import embed_A2, verify_A2
from qsf2.metrics import wilson_ci

BLOCKS_PER_SIDE = IMG // BLOCK
ATTACK_SEED_BASE = 9100
N_TRIALS = 100


def _derive_seed(*parts: Any) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def attack_same_pos_transplant(target_wm: np.ndarray, source_wm: np.ndarray, b: int) -> np.ndarray:
    """Copy full 16x16 block b from source_wm into target_wm at position b."""
    by, bx = divmod(b, BLOCKS_PER_SIDE)
    y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK
    out = target_wm.copy()
    out[y0:y1, x0:x1] = source_wm[y0:y1, x0:x1]
    return np.ascontiguousarray(out, dtype=np.uint8)


def attack_cross_pos_transplant(target_wm: np.ndarray, source_wm: np.ndarray, b_dst: int, b_src: int) -> np.ndarray:
    """Copy full 16x16 block b_src from source_wm into target_wm at position b_dst != b_src."""
    if b_dst == b_src:
        raise ValueError("b_dst and b_src must differ")
    by_d, bx_d = divmod(b_dst, BLOCKS_PER_SIDE)
    by_s, bx_s = divmod(b_src, BLOCKS_PER_SIDE)
    out = target_wm.copy()
    out[by_d * BLOCK : (by_d + 1) * BLOCK, bx_d * BLOCK : (bx_d + 1) * BLOCK] = source_wm[
        by_s * BLOCK : (by_s + 1) * BLOCK, bx_s * BLOCK : (bx_s + 1) * BLOCK
    ]
    return np.ascontiguousarray(out, dtype=np.uint8)


def attack_collage(sources_wm: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Build an image where every block b is taken from a random source in sources_wm."""
    out = np.zeros((IMG, IMG), dtype=np.uint8)
    n_src = len(sources_wm)
    for b in range(N_BLOCKS):
        src_idx = int(rng.integers(0, n_src))
        by, bx = divmod(b, BLOCKS_PER_SIDE)
        y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK
        out[y0:y1, x0:x1] = sources_wm[src_idx][y0:y1, x0:x1]
    return np.ascontiguousarray(out, dtype=np.uint8)


def attack_keyless_reembed(target_wm: np.ndarray, scheme: str, attacker_secrets: dict[str, Any], seed: int) -> np.ndarray:
    """Strip LSBs and re-embed with attacker's fresh key (no real verification secret used)."""
    stripped = (target_wm & np.uint8(0xFE)).astype(np.uint8)
    if scheme == "W1":
        return embed_W1(stripped, attacker_secrets["hmac_key"], seed=seed)["watermarked"]
    if scheme == "W2":
        return embed_W2(stripped, attacker_secrets["hmac_key"], seed=seed)["watermarked"]
    if scheme == "W3":
        return embed_W3(stripped, attacker_secrets["hmac_key"], seed=seed)["watermarked"]
    if scheme == "A2":
        return embed_A2(stripped, attacker_secrets["sig_sk"], seed=seed)["watermarked"]
    if scheme == "B":
        return embed_B(stripped, attacker_secrets["kem_ek"], attacker_secrets["sig_sk"], seed=seed)["watermarked"]
    raise ValueError(scheme)


def attack_key_compromise_forgery(
    target_wm: np.ndarray,
    scheme: str,
    compromised_verifier_secret: dict[str, Any],
    b: int,
) -> np.ndarray:
    """Edit block b using only what a compromised verifier holds."""
    by, bx = divmod(b, BLOCKS_PER_SIDE)
    y0, y1, x0, x1 = by * BLOCK, (by + 1) * BLOCK, bx * BLOCK, (bx + 1) * BLOCK

    if scheme in ("W1", "W2", "W3"):
        key = compromised_verifier_secret["hmac_key"]
        n_sites = 33 if scheme == "W3" else 32
        sites = public_sites_per_block(n_sites)
        site_mask = _sites_to_mask(sites)

        nonce = b""
        if scheme == "W3":
            cred_bits = np.zeros(N_BLOCKS, dtype=np.uint8)
            for bi in range(N_BLOCKS):
                byi, bxi = divmod(bi, BLOCKS_PER_SIDE)
                r, c = divmod(int(sites[bi][32]), BLOCK)
                cred_bits[bi] = np.uint8(int(target_wm[byi * BLOCK + r, bxi * BLOCK + c]) & 1)
            cred_bytes = np.packbits(cred_bits[:112], bitorder="big").tobytes()
            nonce = cred_bytes[6:14]

        # Flip bit 5 at a non-site pixel inside block b
        non_site = next(s for s in range(256) if s not in set(sites[b]))
        rn, cn = divmod(non_site, BLOCK)
        out = target_wm.copy()
        out[y0 + rn, x0 + cn] ^= np.uint8(0x20)

        m_img = mask_canonical(out, site_mask)
        blk_m = np.ascontiguousarray(m_img[y0:y1, x0:x1], dtype=np.uint8).tobytes()
        new_tag = _w_tag(key, scheme, b, blk_m, nonce=nonce)
        tag_bits = np.unpackbits(np.frombuffer(new_tag, dtype=np.uint8), bitorder="big")
        for j in range(SUBDIGEST_BITS):
            r, c = divmod(int(sites[b][j]), BLOCK)
            out[y0 + r, x0 + c] = np.uint8((int(out[y0 + r, x0 + c]) & 0xFE) | int(tag_bits[j]))
        return np.ascontiguousarray(out, dtype=np.uint8)

    if scheme == "A2":
        # Compromised verifier holds only public pk (cannot sign) -> best attack is keyless re-embed
        return attack_keyless_reembed(target_wm, "A2", compromised_verifier_secret["attacker_secrets"], seed=9999 + b)

    if scheme == "B":
        # Compromised verifier holds kem_dk (and sig_pk): can decapsulate K, edit block, re-encrypt payload
        dk = compromised_verifier_secret["kem_dk"]
        cred_sites = sites_B_credential()
        cred_bits = _read_site_bits(target_wm, cred_sites)
        cred_bytes = np.packbits(cred_bits[: FRAMING_BITS + CT_BYTES * 8], bitorder="big").tobytes()
        ct = cred_bytes[6 : 6 + CT_BYTES]
        K = kem_decaps(dk, ct)
        pay_sites = sites_B_payload(K, cred_sites)
        site_mask = _sites_to_mask([cred_sites[bi] + pay_sites[bi] for bi in range(N_BLOCKS)])

        occupied = set(cred_sites[b]) | set(pay_sites[b])
        non_site = next(s for s in range(256) if s not in occupied)
        rn, cn = divmod(non_site, BLOCK)
        out = target_wm.copy()
        out[y0 + rn, x0 + cn] ^= np.uint8(0x20)

        new_payload = block_payload_bits_masked(out, site_mask)
        new_cipher = encrypt_payload(new_payload, K)
        out = _write_site_bits(out, pay_sites, new_cipher.reshape(-1))
        return np.ascontiguousarray(out, dtype=np.uint8)

    raise ValueError(scheme)


def _embed_scheme(img: np.ndarray, scheme: str, secrets: dict[str, Any], seed: int) -> np.ndarray:
    if scheme == "W1":
        return embed_W1(img, secrets["hmac_key"], seed=seed)["watermarked"]
    if scheme == "W2":
        return embed_W2(img, secrets["hmac_key"], seed=seed)["watermarked"]
    if scheme == "W3":
        return embed_W3(img, secrets["hmac_key"], seed=seed)["watermarked"]
    if scheme == "A2":
        return embed_A2(img, secrets["sig_sk"], seed=seed)["watermarked"]
    if scheme == "B":
        return embed_B(img, secrets["kem_ek"], secrets["sig_sk"], seed=seed)["watermarked"]
    raise ValueError(scheme)


def _verify_scheme(img: np.ndarray, scheme: str, secrets: dict[str, Any]) -> dict[str, Any]:
    if scheme == "W1":
        return verify_W1(img, secrets["hmac_key"])
    if scheme == "W2":
        return verify_W2(img, secrets["hmac_key"])
    if scheme == "W3":
        return verify_W3(img, secrets["hmac_key"])
    if scheme == "A2":
        return verify_A2(img, secrets["sig_pk"])
    if scheme == "B":
        return verify_B(img, secrets["kem_dk"], secrets["sig_pk"])
    raise ValueError(scheme)


def main() -> None:
    verify_locked.verify_locked()

    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    assert len(entries) == 50
    imgs = [np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8) for e in entries]

    real_ek, real_dk = kem_keygen(seed=ATTACK_SEED_BASE)
    real_pk, real_sk = sig_keygen(seed=ATTACK_SEED_BASE + 1)
    real_hmac = hashlib.sha3_256(b"QSF2-phase5a-real-hmac-9100").digest()
    real_secrets = {
        "hmac_key": real_hmac,
        "kem_ek": real_ek,
        "kem_dk": real_dk,
        "sig_pk": real_pk,
        "sig_sk": real_sk,
    }

    att_ek, _ = kem_keygen(seed=ATTACK_SEED_BASE + 10)
    att_pk, att_sk = sig_keygen(seed=ATTACK_SEED_BASE + 11)
    att_hmac = hashlib.sha3_256(b"QSF2-phase5a-attacker-hmac-9112").digest()
    attacker_secrets = {
        "hmac_key": att_hmac,
        "kem_ek": att_ek,
        "sig_pk": att_pk,
        "sig_sk": att_sk,
    }

    schemes = ["W1", "W2", "W3", "A2", "B"]
    attacks = [
        "same_pos_transplant",
        "cross_pos_transplant",
        "collage",
        "keyless_reembed",
        "key_compromise_forgery",
    ]

    # Pre-watermark all 50 images per scheme with the SAME issuer/shared key
    wm_corpus: dict[str, list[np.ndarray]] = {}
    for sch in schemes:
        wm_corpus[sch] = [_embed_scheme(imgs[i], sch, real_secrets, seed=ATTACK_SEED_BASE + 100 + i) for i in range(50)]

    results: dict[str, dict[str, Any]] = {sch: {} for sch in schemes}

    for sch in schemes:
        comp_secret: dict[str, Any]
        if sch in ("W1", "W2", "W3"):
            comp_secret = {"hmac_key": real_hmac}
        elif sch == "A2":
            comp_secret = {"sig_pk": real_pk, "attacker_secrets": attacker_secrets}
        else:
            comp_secret = {"kem_dk": real_dk, "sig_pk": real_pk}

        for atk_name in attacks:
            accepted = 0
            flagged_fracs: list[float] = []
            for t in range(N_TRIALS):
                rng = np.random.default_rng(_derive_seed(ATTACK_SEED_BASE, sch, atk_name, t))
                tgt_idx = int(rng.integers(0, 50))
                src_idx = int((tgt_idx + 1 + rng.integers(0, 49)) % 50)
                b_dst = int(rng.integers(0, N_BLOCKS))
                b_src = int((b_dst + 1 + rng.integers(0, N_BLOCKS - 1)) % N_BLOCKS)

                tgt_wm = wm_corpus[sch][tgt_idx]
                src_wm = wm_corpus[sch][src_idx]

                if atk_name == "same_pos_transplant":
                    cand = attack_same_pos_transplant(tgt_wm, src_wm, b_dst)
                elif atk_name == "cross_pos_transplant":
                    cand = attack_cross_pos_transplant(tgt_wm, src_wm, b_dst, b_src)
                elif atk_name == "collage":
                    pool_indices = [tgt_idx] + [int(x) for x in rng.choice([j for j in range(50) if j != tgt_idx], size=19, replace=False)]
                    pool_wms = [wm_corpus[sch][idx] for idx in pool_indices]
                    cand = attack_collage(pool_wms, rng)
                elif atk_name == "keyless_reembed":
                    cand = attack_keyless_reembed(tgt_wm, sch, attacker_secrets, seed=ATTACK_SEED_BASE + 5000 + t)
                elif atk_name == "key_compromise_forgery":
                    cand = attack_key_compromise_forgery(tgt_wm, sch, comp_secret, b_dst)
                else:
                    raise ValueError(atk_name)

                vr = _verify_scheme(cand, sch, real_secrets)
                if vr["authentic_strict"]:
                    accepted += 1
                flagged_fracs.append(float(vr["n_flagged"] / N_BLOCKS))

            results[sch][atk_name] = {
                "n_trials": N_TRIALS,
                "accepted_count": accepted,
                "acceptance_rate": wilson_ci(accepted, N_TRIALS),
                "mean_flagged_fraction": float(np.mean(flagged_fracs)),
            }

    doc = {
        "phase": "5a",
        "attack_seed_base": ATTACK_SEED_BASE,
        "n_trials_per_cell": N_TRIALS,
        "schemes": schemes,
        "attacks": attacks,
        "results": results,
    }
    io_utils.write_json("results_v2/phase5a/attacks.json", doc, overwrite=True, seed=ATTACK_SEED_BASE, mode="classical")

    print("PHASE_5A_ATTACKS_DONE")
    for sch in schemes:
        for atk_name in attacks:
            r = results[sch][atk_name]
            ci = r["acceptance_rate"]
            print(
                f"{sch:4s} | {atk_name:23s} | acc={r['accepted_count']:3d}/100 "
                f"({ci['rate']:.4f}[{ci['ci_low']:.4f},{ci['ci_high']:.4f}]) mean_flag={r['mean_flagged_fraction']:.4f}"
            )


if __name__ == "__main__":
    main()

