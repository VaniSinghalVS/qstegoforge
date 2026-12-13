"""Standalone script for running quantum vs classical equivalence on all 4 images in PowerShell."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_utils import write_json
from qsf2.crypto import IMG, kem_keygen
from qsf2.scheme import embed, verify
from verify_locked import verify_locked


def load_gray_pil(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def main() -> int:
    n_locked = verify_locked()
    print(f"[verify_locked] OK: {n_locked} hashes verified.")

    ek, dk = kem_keygen(seed=2000)
    images = []
    for name, rel in [
        ("celeba/001.png", "datasets/celeba/001.png"),
        ("coco/001.png", "datasets/coco/001.png"),
        ("documents/001.png", "datasets/documents/001.png"),
    ]:
        p = REPO_ROOT / rel
        arr = load_gray_pil(p)
        images.append((name, arr, hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(arr.tobytes()).hexdigest()))

    synth = np.random.default_rng(777).integers(0, 256, size=(IMG, IMG), dtype=np.uint8)
    images.append(("synthetic_rng777", synth, None, hashlib.sha256(synth.tobytes()).hexdigest()))

    runs = []
    for idx, (name, arr, file_sha, pixel_sha) in enumerate(images):
        seed = 2100 + idx
        res_c = embed(arr, ek, seed=seed, mode="classical")
        res_q = embed(arr, ek, seed=seed, mode="quantum")
        emb_eq = bool(np.array_equal(res_q.watermarked, res_c.watermarked) and res_q.ct == res_c.ct)

        ver_clean_c = verify(res_q.watermarked, dk, res_q.ct, mode="classical")
        ver_clean_q = verify(res_q.watermarked, dk, res_q.ct, mode="quantum")
        clean_eq = bool(ver_clean_q.fields_equal(ver_clean_c))

        tampered = res_q.watermarked.copy()
        tampered[32:64, 48:80] = 0
        ver_tam_c = verify(tampered, dk, res_q.ct, mode="classical")
        ver_tam_q = verify(tampered, dk, res_q.ct, mode="quantum")
        tam_eq = bool(ver_tam_q.fields_equal(ver_tam_c))

        print(f"[{name}] embed_eq={emb_eq}, verify_clean_eq={clean_eq}, verify_tampered_eq={tam_eq}")
        runs.append(
            {
                "image": name,
                "file_sha256": file_sha,
                "pixel_sha256": pixel_sha,
                "embed_seed": seed,
                "embed_eq": emb_eq,
                "verify_clean_eq": clean_eq,
                "verify_tampered_eq": tam_eq,
            }
        )

    write_json(
        REPO_ROOT / "results_v2" / "phase2_1" / "quantum_equiv_all4.json",
        {"runs": runs},
        overwrite=True,
        seed=2000,
        mode="phase2_1_quantum_all4",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

