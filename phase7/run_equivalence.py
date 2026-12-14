"""Phase 7 Task 2: Equivalence experiments for A3 quantum vs classical across 4 smoke images and d in {8, 32}."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from qsf2.a3 import embed_A3, verify_A3
from qsf2.a3_quantum import embed_A3_quantum, verify_A3_quantum
from qsf2.crypto import IMG, sig_keygen
from qsf2.sweep import CRED_STREAM_BITS, _cached_sites_and_mask, sweep_config

SEED_BASE = 9800
D_LIST = (8, 32)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_smoke_images() -> list[dict[str, Any]]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for e in manifest["entries"]:
        if e["dataset"] not in seen:
            seen.add(e["dataset"])
            p = REPO_ROOT / e["rel_path"]
            arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
            out.append(
                {
                    "name": f"{e['dataset']}/{e['filename']}",
                    "rel_path": e["rel_path"],
                    "file_sha256": _sha256_bytes(p.read_bytes()),
                    "pixel_sha256": _sha256_bytes(arr.tobytes()),
                    "img": arr,
                }
            )
    synth = np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    out.append(
        {
            "name": "synthetic_rng777",
            "rel_path": None,
            "file_sha256": None,
            "pixel_sha256": _sha256_bytes(synth.tobytes()),
            "img": synth,
        }
    )
    return out


def _verify_dicts_equal(d_q: dict[str, Any], d_c: dict[str, Any]) -> bool:
    if d_q.keys() != d_c.keys():
        return False
    for k in d_c:
        vq, vc = d_q[k], d_c[k]
        if isinstance(vc, np.ndarray):
            if not np.array_equal(vq, vc):
                return False
        else:
            if vq != vc:
                return False
    return True


def _make_tampered_cases(wm: np.ndarray, d: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    # 1. Aligned block blackout (32x32 aligned to 16x16 grid)
    bx = int(rng.integers(0, 15)) * 16
    by = int(rng.integers(0, 15)) * 16
    atk_blackout = wm.copy()
    atk_blackout[by : by + 32, bx : bx + 32] = 0

    # 2. Gaussian blur of a 64x64 region (via PIL ImageFilter, no cv2)
    gx = int(rng.integers(0, IMG - 64 + 1))
    gy = int(rng.integers(0, IMG - 64 + 1))
    blurred_full = np.asarray(
        Image.fromarray(wm, mode="L").filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.uint8
    )
    atk_blur = wm.copy()
    atk_blur[gy : gy + 64, gx : gx + 64] = blurred_full[gy : gy + 64, gx : gx + 64]

    # 3. Copy-move of a 32x32 region
    sx = int(rng.integers(0, IMG - 32 + 1))
    sy = int(rng.integers(0, IMG - 32 + 1))
    dx = (sx + 96) % (IMG - 32 + 1)
    dy = (sy + 96) % (IMG - 32 + 1)
    atk_cm = wm.copy()
    atk_cm[dy : dy + 32, dx : dx + 32] = wm[sy : sy + 32, sx : sx + 32]

    # 4. LSB-only edit at a non-site pixel
    sites, site_mask = _cached_sites_and_mask(16, d)
    non_sites = np.argwhere(~site_mask)
    ns_pick = non_sites[int(rng.integers(0, len(non_sites)))]
    atk_nonsite_lsb = wm.copy()
    atk_nonsite_lsb[int(ns_pick[0]), int(ns_pick[1])] ^= np.uint8(1)

    # 5. LSB-only edit at a pad site
    cfg = sweep_config(16, d)
    c = cfg["c"]
    pad_bit = int(rng.integers(CRED_STREAM_BITS, cfg["n_blocks"] * c))
    pb = pad_bit // c
    pj = d + (pad_bit % c)
    pby, pbx = divmod(pb, 16)
    pr, pc = divmod(int(sites[pb][pj]), 16)
    atk_pad_lsb = wm.copy()
    atk_pad_lsb[pby * 16 + pr, pbx * 16 + pc] ^= np.uint8(1)

    return {
        "aligned_blackout_32": atk_blackout,
        "gaussian_blur_64": atk_blur,
        "copy_move_32": atk_cm,
        "non_site_lsb_flip": atk_nonsite_lsb,
        "pad_site_lsb_flip": atk_pad_lsb,
    }


def main() -> None:
    verify_locked.verify_locked()

    smoke = _load_smoke_images()
    pk, sk = sig_keygen(seed=SEED_BASE + 1)

    records: list[dict[str, Any]] = []
    all_passed = True

    for d in D_LIST:
        for idx, item in enumerate(smoke):
            t0 = time.perf_counter()
            seed_emb = SEED_BASE + 100 + d * 10 + idx
            r_c = embed_A3(item["img"], 16, d, sk, seed=seed_emb)
            r_q = embed_A3_quantum(item["img"], d, sk, seed=seed_emb)

            embed_eq = bool(np.array_equal(r_q["watermarked"], r_c["watermarked"]))
            decode_256_ok = all(st["nonzero_states"] == 256 for st in r_q["quantum_block_stats"])

            v_clean_c = verify_A3(r_c["watermarked"], 16, d, pk)
            v_clean_q = verify_A3_quantum(r_q["watermarked"], d, pk)
            clean_eq = _verify_dicts_equal(v_clean_q, v_clean_c)

            tampers = _make_tampered_cases(r_c["watermarked"], d, seed=SEED_BASE + 500 + d * 10 + idx)
            tamper_results: dict[str, Any] = {}
            for tname, atk_img in tampers.items():
                vt_c = verify_A3(atk_img, 16, d, pk)
                vt_q = verify_A3_quantum(atk_img, d, pk)
                eq = _verify_dicts_equal(vt_q, vt_c)
                detected = (not vt_q["authentic_strict"]) and (not vt_c["authentic_strict"])
                if not (eq and detected):
                    all_passed = False
                tamper_results[tname] = {
                    "verify_eq": eq,
                    "both_detected": detected,
                    "n_flagged": vt_q["n_flagged"],
                    "sig_valid": vt_q["sig_valid"],
                    "pad_ok": vt_q["pad_ok"],
                }

            if not (embed_eq and decode_256_ok and clean_eq and v_clean_q["authentic_strict"]):
                all_passed = False

            rec = {
                "d": d,
                "image": item["name"],
                "file_sha256": item["file_sha256"],
                "pixel_sha256": item["pixel_sha256"],
                "embed_seed": seed_emb,
                "embed_eq": embed_eq,
                "decode_256_ok": decode_256_ok,
                "clean_verify_eq": clean_eq,
                "clean_authentic_strict": bool(v_clean_q["authentic_strict"]),
                "tamper_cases": tamper_results,
                "elapsed_sec": float(time.perf_counter() - t0),
            }
            records.append(rec)
            print(
                f"[EQUIV d={d:2d} {item['name']:18s}] emb_eq={embed_eq} clean_eq={clean_eq} "
                f"tampers_eq={all(v['verify_eq'] for v in tamper_results.values())} "
                f"tampers_det={all(v['both_detected'] for v in tamper_results.values())} "
                f"({rec['elapsed_sec']:.1f}s)",
                flush=True,
            )

    doc = {
        "phase": "7",
        "seed_base": SEED_BASE,
        "all_passed": all_passed,
        "n_image_d_pairs": len(records),
        "records": records,
    }
    io_utils.write_json("results_v2/phase7/equivalence.json", doc, overwrite=True, seed=SEED_BASE, mode="quantum")
    print(f"PHASE_7_EQUIVALENCE_DONE all_passed={all_passed}", flush=True)


if __name__ == "__main__":
    main()

