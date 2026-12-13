"""Phase 0.1 variability check of the OLD pipeline (classical_spatial & classical_frequency)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_utils import write_json
from src.embedder import embed_pipeline
from src.verifier import verify_pipeline
from verify_locked import verify_locked

PHASE0_DIR = REPO_ROOT / "results_v2" / "phase0"
TMP_DIR = PHASE0_DIR / "tmp_variability"
SEEDS = list(range(1000, 1030))
TARGETS = [("celeba", "001.png"), ("coco", "001.png"), ("documents", "001.png")]
MODES = ["classical_spatial", "classical_frequency"]


def _check_kyber_drbg_support() -> tuple[bool, str]:
    from kyber_py.kyber import Kyber512

    if not hasattr(Kyber512, "set_drbg_seed"):
        return False, "Kyber512 has no set_drbg_seed method"
    try:
        import Crypto.Cipher.AES  # noqa: F401
        return True, "Kyber512.set_drbg_seed supported via pycryptodome"
    except ImportError as exc:
        return (
            False,
            f"Kyber512.set_drbg_seed requires pycryptodome (Crypto.Cipher.AES), not installed: {exc}",
        )


def _summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> int:
    verified = verify_locked()
    print(f"[verify_locked] OK: {verified} hashes verified.")

    kyber_seeded, kyber_note = _check_kyber_drbg_support()
    print(f"[kyber_drbg] supported={kyber_seeded} ({kyber_note})")

    locked_psnr_ssim = json.loads(
        (REPO_ROOT / "results" / "psnr_ssim.json").read_text(encoding="utf-8")
    )
    locked_index = {
        (r["domain"], r["image_name"], r["embedding_mode"]): r
        for r in locked_psnr_ssim
    }

    snapshot = json.loads(
        (PHASE0_DIR / "old_pipeline_snapshot.json").read_text(encoding="utf-8")
    )
    snapshot_index = {
        (r["domain"], r["filename"], r["embedding_mode"]): r
        for r in snapshot["runs"]
    }

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    created_tmp_files: list[Path] = []
    entries = []

    try:
        for domain, filename in TARGETS:
            img_path = REPO_ROOT / "datasets" / domain / filename
            img_orig_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_orig_bgr is None:
                raise RuntimeError(f"Failed to read image: {img_path}")
            img_orig_rgb = cv2.cvtColor(img_orig_bgr, cv2.COLOR_BGR2RGB)

            for mode in MODES:
                runs = []
                for seed in SEEDS:
                    random.seed(seed)
                    np.random.seed(seed)
                    if kyber_seeded:
                        from kyber_py.kyber import Kyber512

                        seed_bytes = hashlib.sha3_512(f"qstegoforge-seed-{seed}".encode("utf-8")).digest()[:48]
                        Kyber512.set_drbg_seed(seed_bytes)

                    tmp_out = TMP_DIR / f"wm_{domain}_{mode}_seed{seed}_{filename}"
                    created_tmp_files.append(tmp_out)

                    sink = io.StringIO()
                    with contextlib.redirect_stdout(sink):
                        meta = embed_pipeline(str(img_path), str(tmp_out), embedding_mode=mode)
                        ver = verify_pipeline(str(tmp_out), meta, embedding_mode=mode)

                    img_wm_bgr = cv2.imread(str(tmp_out), cv2.IMREAD_COLOR)
                    if img_wm_bgr is None:
                        raise RuntimeError(f"Failed to read watermarked image: {tmp_out}")
                    img_wm_rgb = cv2.cvtColor(img_wm_bgr, cv2.COLOR_BGR2RGB)
                    h = min(img_orig_rgb.shape[0], img_wm_rgb.shape[0])
                    w = min(img_orig_rgb.shape[1], img_wm_rgb.shape[1])

                    psnr_val = float(psnr(img_orig_rgb[:h, :w], img_wm_rgb[:h, :w], data_range=255))
                    ssim_val = float(ssim(img_orig_rgb[:h, :w], img_wm_rgb[:h, :w], channel_axis=2))
                    dr_val = float(ver["detection_rate"])

                    runs.append(
                        {
                            "seed": seed,
                            "private_key_sha256": hashlib.sha256(meta["private_key"]).hexdigest(),
                            "ciphertext_sha256": hashlib.sha256(meta["ciphertext"]).hexdigest(),
                            "psnr": psnr_val,
                            "ssim": ssim_val,
                            "detection_rate": dr_val,
                        }
                    )

                locked_row = locked_index[(domain, filename, mode)]
                snap_row = snapshot_index[(domain, filename, mode)]

                psnr_stats = _summarize([r["psnr"] for r in runs])
                ssim_stats = _summarize([r["ssim"] for r in runs])
                dr_stats = _summarize([r["detection_rate"] for r in runs])

                print(
                    f"[{domain}/{filename} | {mode}] "
                    f"PSNR mean={psnr_stats['mean']:.6f} sd={psnr_stats['sd']:.6f} "
                    f"min={psnr_stats['min']:.6f} max={psnr_stats['max']:.6f} | "
                    f"SSIM mean={ssim_stats['mean']:.6f} | DR mean={dr_stats['mean']:.6f}"
                )

                entries.append(
                    {
                        "domain": domain,
                        "filename": filename,
                        "embedding_mode": mode,
                        "n_runs": len(runs),
                        "psnr_stats": psnr_stats,
                        "ssim_stats": ssim_stats,
                        "detection_rate_stats": dr_stats,
                        "locked": {
                            "psnr": float(locked_row["psnr"]),
                            "ssim": float(locked_row["ssim"]),
                        },
                        "snapshot": {
                            "psnr": float(snap_row["psnr"]),
                            "detection_rate": float(snap_row["detection_rate"]),
                        },
                        "runs": runs,
                    }
                )
    finally:
        deleted_count = 0
        for f in created_tmp_files:
            if f.exists():
                f.unlink()
                deleted_count += 1
        if TMP_DIR.exists() and not any(TMP_DIR.iterdir()):
            TMP_DIR.rmdir()
        print(f"[cleanup] Deleted {deleted_count} temporary watermarked files in tmp_variability/.")

    out = {
        "images": [f"{d}/{f}" for d, f in TARGETS],
        "modes": MODES,
        "seeds": SEEDS,
        "runs_per_entry": len(SEEDS),
        "kyber_deterministic_seeding": kyber_seeded,
        "kyber_seeding_note": kyber_note,
        "sd_definition": "sample standard deviation (ddof=1)",
        "entry_count": len(entries),
        "entries": entries,
    }
    write_json(
        PHASE0_DIR / "variability.json",
        out,
        overwrite=False,
        seed=SEEDS[0],
        mode="classical_spatial+classical_frequency",
    )
    print(f"[variability] Wrote {PHASE0_DIR / 'variability.json'} with {len(entries)} entries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
