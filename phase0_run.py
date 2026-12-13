"""Phase 0 harness runner: dataset freeze, env, baseline pytest, old pipeline snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import psutil
from skimage.metrics import peak_signal_noise_ratio as psnr

from io_utils import REPO_ROOT, write_json
from src.embedder import embed_pipeline
from src.verifier import verify_pipeline
from verify_locked import verify_locked

PHASE0_DIR = REPO_ROOT / "results_v2" / "phase0"
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dataset_freeze() -> dict:
    manifest_path = REPO_ROOT / "datasets" / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    entries = []
    missing_count = 0
    for item in manifest:
        dataset = item["dataset"]
        filename = item["filename"]
        rel_path = f"datasets/{dataset}/{filename}"
        full_path = REPO_ROOT / rel_path
        if full_path.is_file():
            entries.append(
                {
                    "dataset": dataset,
                    "filename": filename,
                    "rel_path": rel_path,
                    "source_file": item.get("source_file"),
                    "sha256": sha256_file(full_path),
                    "size_bytes": full_path.stat().st_size,
                    "status": "ok",
                }
            )
        else:
            missing_count += 1
            entries.append(
                {
                    "dataset": dataset,
                    "filename": filename,
                    "rel_path": rel_path,
                    "source_file": item.get("source_file"),
                    "sha256": None,
                    "size_bytes": None,
                    "status": "missing",
                    "reason": "File not found on disk",
                }
            )

    out = {
        "manifest_path": "datasets/dataset_manifest.json",
        "manifest_count": len(manifest),
        "entry_count": len(entries),
        "missing_count": missing_count,
        "entries": entries,
    }
    write_json(PHASE0_DIR / "dataset_hashes.json", out, overwrite=True, seed=SEED, mode="phase0")
    return out


def run_env_record() -> dict:
    pip_proc = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
    )
    pip_freeze = [line.strip() for line in pip_proc.stdout.splitlines() if line.strip()]
    vm = psutil.virtual_memory()
    out = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "cpu": {
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
        },
        "ram": {
            "total_bytes": vm.total,
            "total_gb": round(vm.total / (1024**3), 2),
        },
        "pip_freeze_returncode": pip_proc.returncode,
        "pip_freeze": pip_freeze,
    }
    write_json(PHASE0_DIR / "env.json", out, overwrite=True, seed=SEED, mode="phase0")
    return out


def run_baseline_tests() -> dict:
    cmd = [sys.executable, "-m", "pytest", "tests/", "-v"]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")

    def _extract_count(pattern: str) -> int:
        m = re.search(pattern, combined)
        return int(m.group(1)) if m else 0

    passed = _extract_count(r"(\d+)\s+passed")
    failed = _extract_count(r"(\d+)\s+failed")
    errors = _extract_count(r"(\d+)\s+error")
    skipped = _extract_count(r"(\d+)\s+skipped")
    collected_m = re.search(r"collected\s+(\d+)\s+item", combined)
    total = int(collected_m.group(1)) if collected_m else (passed + failed + errors + skipped)

    out = {
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
    write_json(PHASE0_DIR / "baseline_tests.json", out, overwrite=True, seed=SEED, mode="phase0")
    return out


def run_old_pipeline_snapshot() -> dict:
    manifest = json.loads((REPO_ROOT / "datasets" / "dataset_manifest.json").read_text(encoding="utf-8"))
    # Select 3 images: first from each domain (celeba, coco, documents)
    selected = []
    seen_domains = set()
    for item in manifest:
        d = item["dataset"]
        if d not in seen_domains:
            seen_domains.add(d)
            selected.append(item)
        if len(selected) == 3:
            break

    modes = ["classical_spatial", "classical_frequency"]
    runs = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for item in selected:
            domain = item["dataset"]
            filename = item["filename"]
            img_path = REPO_ROOT / "datasets" / domain / filename
            img_orig = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            img_orig_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)

            for mode in modes:
                random.seed(SEED)
                np.random.seed(SEED)
                out_path = Path(tmpdir) / f"wm_{domain}_{mode}_{filename}"
                meta = embed_pipeline(str(img_path), str(out_path), embedding_mode=mode)
                ver = verify_pipeline(str(out_path), meta, embedding_mode=mode)

                img_wm = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
                img_wm_rgb = cv2.cvtColor(img_wm, cv2.COLOR_BGR2RGB)
                h = min(img_orig_rgb.shape[0], img_wm_rgb.shape[0])
                w = min(img_orig_rgb.shape[1], img_wm_rgb.shape[1])
                psnr_val = float(psnr(img_orig_rgb[:h, :w], img_wm_rgb[:h, :w], data_range=255))

                runs.append(
                    {
                        "domain": domain,
                        "filename": filename,
                        "embedding_mode": mode,
                        "detection_rate": float(ver["detection_rate"]),
                        "is_authentic": bool(ver["is_authentic"]),
                        "psnr": psnr_val,
                    }
                )

    locked_psnr = json.loads((REPO_ROOT / "results" / "psnr_ssim.json").read_text(encoding="utf-8"))
    locked_summary = {}
    for mode in modes:
        vals = [float(r["psnr"]) for r in locked_psnr if r.get("embedding_mode") == mode]
        locked_summary[mode] = {
            "count": len(vals),
            "psnr_min": min(vals) if vals else None,
            "psnr_max": max(vals) if vals else None,
        }

    out = {
        "seed": SEED,
        "selected_images": [f"{s['dataset']}/{s['filename']}" for s in selected],
        "modes": modes,
        "runs": runs,
        "locked_psnr_ssim_comparison": locked_summary,
    }
    write_json(
        PHASE0_DIR / "old_pipeline_snapshot.json",
        out,
        overwrite=True,
        seed=SEED,
        mode="classical_spatial+classical_frequency",
    )
    return out


def main() -> int:
    verified = verify_locked()
    print(f"[verify_locked] OK: {verified} hashes verified.")

    ds = run_dataset_freeze()
    print(f"[dataset_freeze] manifest_count={ds['manifest_count']}, entry_count={ds['entry_count']}, missing={ds['missing_count']}")

    env = run_env_record()
    print(f"[env] Python={env['python_version']}, OS={env['os']['platform']}, pip_packages={len(env['pip_freeze'])}")

    tests = run_baseline_tests()
    print(f"[baseline_tests] returncode={tests['returncode']}, total={tests['total_tests']}, passed={tests['passed']}, failed={tests['failed']}, errors={tests['errors']}")

    snap = run_old_pipeline_snapshot()
    print(f"[old_pipeline_snapshot] runs={len(snap['runs'])}, locked_modes={list(snap['locked_psnr_ssim_comparison'].keys())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

