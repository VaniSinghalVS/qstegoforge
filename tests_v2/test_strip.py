"""Tests for Phase 6b metadata stripping and lossless/destructive round trips."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase6b.ops import (
    build_standin_png_bytes,
    check_standin_chunk_and_verify,
    list_png_chunk_types,
    magick_available,
    pixel_exact,
    run_operation,
    strip_ancillary_png_chunks,
)
from phase6b.run_strip import OPERATIONS, _pil_png_bytes
from qsf2.a3 import embed_A3, verify_A3
from qsf2.crypto import sig_keygen


def _load_images(n: int = 10) -> list[np.ndarray]:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return [
        np.asarray(Image.open(REPO_ROOT / e["rel_path"]).convert("L"), dtype=np.uint8)
        for e in manifest["entries"][:n]
    ]


def test_pixel_exact_detects_plus_one():
    img = _load_images(1)[0]
    assert pixel_exact(img, img.copy()) is True
    mod = img.copy()
    mod[0, 0] = np.uint8((int(mod[0, 0]) + 1) & 0xFF)
    assert pixel_exact(img, mod) is False


def test_l10_keeps_critical_chunks_only_and_drops_standin():
    img = _load_images(1)[0]
    pk, sk = sig_keygen(seed=9601)
    si_bytes = build_standin_png_bytes(img, pk, sk, seed=9602)

    chunks_before = list_png_chunk_types(si_bytes)
    assert "iTXt" in chunks_before
    surv_before, sig_before = check_standin_chunk_and_verify(si_bytes, img)
    assert surv_before is True and sig_before is True

    stripped_bytes = strip_ancillary_png_chunks(si_bytes)
    chunks_after = list_png_chunk_types(stripped_bytes)
    assert set(chunks_after).issubset({"IHDR", "PLTE", "IDAT", "IEND"})
    assert "IHDR" in chunks_after and "IDAT" in chunks_after and "IEND" in chunks_after
    assert "iTXt" not in chunks_after

    surv_after, sig_after = check_standin_chunk_and_verify(stripped_bytes, img)
    assert surv_after is False and sig_after is False


def test_operations_deterministic_and_a3_matches_pixel_exactness_10_images():
    imgs = _load_images(10)
    pk, sk = sig_keygen(seed=9601)
    wms = [embed_A3(img, 16, 32, sk, seed=9610 + i)["watermarked"] for i, img in enumerate(imgs)]
    wm_pngs = [_pil_png_bytes(wm) for wm in wms]

    destructive_changed = {op: False for op in OPERATIONS if op.startswith("D")}

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_dir = Path(tmp_s)
        for op_id in OPERATIONS:
            if op_id == "L12" and not magick_available():
                continue
            # Determinism check on image 0
            r1 = run_operation(op_id, wm_pngs[0], seed=9650, tmp_dir=tmp_dir)
            r2 = run_operation(op_id, wm_pngs[0], seed=9650, tmp_dir=tmp_dir)
            assert np.array_equal(r1["array"], r2["array"]), f"{op_id} not deterministic"

            for i in range(10):
                res = run_operation(op_id, wm_pngs[i], seed=9660 + i, tmp_dir=tmp_dir)
                out = res["array"]
                is_exact = pixel_exact(wms[i], out)
                if op_id.startswith("D") and not is_exact:
                    destructive_changed[op_id] = True
                vr = verify_A3(out, 16, 32, pk)
                assert vr["authentic_strict"] is is_exact, (
                    f"{op_id} image {i}: authentic_strict={vr['authentic_strict']} != pixel_exact={is_exact}"
                )

    for op_id, changed in destructive_changed.items():
        assert changed is True, f"Destructive operation {op_id} did not change pixels on any of 10 images"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, phase6b.ops, phase6b.run_strip, qsf2.a3; "
            "assert 'qiskit' not in sys.modules and 'qiskit_aer' not in sys.modules",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

