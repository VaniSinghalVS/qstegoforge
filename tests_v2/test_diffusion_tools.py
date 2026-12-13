"""Tests for Phase 3b diffusion edit generation, ingestion, and compositing tools."""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase3b.composite import composite, raw_only
from phase3b.generate_edits import (
    CSV_FIELDS,
    IMG_SIZE,
    PROMPTS,
    _save_no_overwrite,
    load_corpus_subset,
    make_mask_and_prompt,
    run_generation,
)


def test_corpus_subset_counts_and_deterministic_masks():
    subset = load_corpus_subset(REPO_ROOT)
    assert len(subset) == 20
    assert sum(1 for e in subset if e["dataset"] == "celeba") == 8
    assert sum(1 for e in subset if e["dataset"] == "coco") == 8
    assert sum(1 for e in subset if e["dataset"] == "documents") == 4

    for entry in subset[:5]:
        for size in (64, 128):
            r1, m1, p1, s1 = make_mask_and_prompt(5100, entry["rel_path"], size)
            r2, m2, p2, s2 = make_mask_and_prompt(5100, entry["rel_path"], size)
            assert r1 == r2
            assert np.array_equal(m1, m2)
            assert p1 == p2 and p1 in PROMPTS
            assert s1 == s2

            x0, y0, x1, y1 = r1
            assert 0 <= x0 < x1 <= IMG_SIZE
            assert 0 <= y0 < y1 <= IMG_SIZE
            assert (x1 - x0) == size and (y1 - y0) == size
            assert m1.shape == (IMG_SIZE, IMG_SIZE) and m1.dtype == np.uint8
            assert set(np.unique(m1).tolist()).issubset({0, 255})
            assert int(np.sum(m1 == 255)) == size * size


def test_stub_generation_resumable_csv_append_and_no_overwrite(tmp_path: Path):
    out_dir = tmp_path / "diffusion_out"

    # First run: limit=2
    res1 = run_generation(
        repo_root=REPO_ROOT,
        model_path="stub",
        out_dir=out_dir,
        seed_base=5100,
        limit=2,
        stub=True,
    )
    assert res1["generated"] == 2
    assert res1["skipped"] == 0

    csv_path = out_dir / "edits_index.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows1 = list(csv.DictReader(f))
    assert len(rows1) == 2
    assert list(rows1[0].keys()) == CSV_FIELDS

    raw0 = out_dir / rows1[0]["raw_path"]
    mask0 = out_dir / rows1[0]["mask_path"]
    raw0_bytes = raw0.read_bytes()
    mask0_bytes = mask0.read_bytes()

    # Second run: limit=2 more (skips first 2, appends 2 more)
    res2 = run_generation(
        repo_root=REPO_ROOT,
        model_path="stub",
        out_dir=out_dir,
        seed_base=5100,
        limit=2,
        stub=True,
    )
    assert res2["generated"] == 2
    assert res2["skipped"] == 2

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) == 4
    assert raw0.read_bytes() == raw0_bytes
    assert mask0.read_bytes() == mask0_bytes

    # Refuses to overwrite existing file directly
    from PIL import Image

    with pytest.raises(FileExistsError):
        _save_no_overwrite(Image.new("L", (256, 256), 0), raw0)

    # Refuses partial edit pair
    raw_orphan = out_dir / "raw" / "celeba_003_64.png"
    Image.new("L", (256, 256), 0).save(raw_orphan)
    with pytest.raises(FileExistsError):
        run_generation(
            repo_root=REPO_ROOT,
            model_path="stub",
            out_dir=out_dir,
            seed_base=5100,
            limit=1,
            stub=True,
        )


def test_composite_and_raw_only():
    rng = np.random.default_rng(123)
    wm = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
    raw = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[32:96, 48:112] = 255

    comp = composite(wm, raw, mask)
    outside = mask == 0
    inside = mask == 255
    assert np.array_equal(comp[outside], wm[outside])
    assert np.array_equal(comp[inside], raw[inside])

    ro = raw_only(raw)
    assert np.array_equal(ro, raw)
    assert ro is not raw


def test_generate_edits_allowed_imports_only():
    src_path = REPO_ROOT / "phase3b" / "generate_edits.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_roots.add(node.module.split(".")[0])

    forbidden = {"qsf2", "cv2", "qiskit", "qiskit_aer", "scipy", "skimage"}
    assert imported_roots.isdisjoint(forbidden), f"Forbidden imports found: {imported_roots & forbidden}"

    allowed_third_party = {"numpy", "PIL", "torch", "diffusers", "transformers", "accelerate", "safetensors"}
    stdlib_names = set(sys.stdlib_module_names)
    unexpected = imported_roots - stdlib_names - allowed_third_party
    assert not unexpected, f"Unexpected non-stdlib imports: {unexpected}"

