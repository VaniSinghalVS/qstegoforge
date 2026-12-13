"""Tests for Phase 4b adapter, diffusion manifest verification, composited GT, and seed parity."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase3a_1.run_phase3a_1 import MASTER_SEED, _derived_seed
from phase3b.composite import composite
from phase4b.adapter import embed_variant, verify_variant
from phase4b.run_diffusion import MANIFEST_DEFAULT, verify_and_load_manifest
from qsf2.attacks import attack_blackout
from qsf2.crypto import kem_keygen, sig_keygen
from qsf2.hybrid import verify_A, verify_B
from qsf2.metrics import block_ground_truth, pixel_changed_any


def _first_image() -> np.ndarray:
    manifest = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    return np.asarray(Image.open(REPO_ROOT / manifest["entries"][0]["rel_path"]).convert("L"), dtype=np.uint8)


def test_adapter_fields_and_direct_hybrid_equivalence():
    img = _first_image()
    ek, dk = kem_keygen(seed=3100)
    pk, sk = sig_keygen(seed=3101)

    expected_fields = {
        "authentic_global",
        "authentic_strict",
        "tamper_map",
        "mismatch_counts",
        "tamper_score",
        "n_flagged",
        "dbit_mismatch_total",
        "sig_valid",
        "framing_ok",
        "flagged_blocks",
        "corrupted_info",
    }

    for variant in ("A", "B"):
        er = embed_variant(variant, img, ek=ek, sk=sk, seed=3100)
        atk, _ = attack_blackout(er.watermarked, np.random.default_rng(12345), 32)
        vr = verify_variant(variant, atk, dk=dk, pk=pk)

        for field in expected_fields:
            assert hasattr(vr, field)

        direct = verify_A(atk, pk) if variant == "A" else verify_B(atk, dk, pk)
        assert vr.authentic_strict == direct["authentic_strict"]
        assert vr.sig_valid == direct["sig_valid"]
        assert vr.framing_ok == direct["framing_ok"]
        assert vr.n_flagged == direct["n_flagged"]
        assert vr.flagged_blocks == direct["flagged_blocks"]
        assert np.array_equal(vr.tamper_map, direct["tamper_map"])
        assert np.array_equal(vr.mismatch_counts, direct["mismatch_counts"])
        assert np.allclose(vr.tamper_score, direct["tamper_score"])


def test_composited_gt_equals_actual_pixel_diff_blocks_5_edits():
    edits = verify_and_load_manifest(MANIFEST_DEFAULT, REPO_ROOT)[:5]
    ek, _ = kem_keygen(seed=8100)
    _, sk = sig_keygen(seed=8101)

    for idx, e in enumerate(edits):
        er = embed_variant("B", e["orig_arr"], ek=ek, sk=sk, seed=8101 + idx)
        wm = er.watermarked
        comp = composite(wm, e["raw_arr"], e["mask_arr"])
        gt_blk = block_ground_truth(pixel_changed_any(wm, comp))
        manual_blk = block_ground_truth(wm != comp)
        assert np.array_equal(gt_blk, manual_blk)
        # Outside mask must have zero pixel changes
        assert np.array_equal(comp[e["mask_arr"] == 0], wm[e["mask_arr"] == 0])


def test_manifest_hash_refusal_on_tampered_copy(tmp_path: Path):
    manifest_src = json.loads(MANIFEST_DEFAULT.read_text(encoding="utf-8"))
    temp_repo = tmp_path / "repo"
    (temp_repo / "datasets").mkdir(parents=True, exist_ok=True)

    # Copy all 40 edits + source images into temp_repo
    for e in manifest_src["validated_edits"]:
        for rel_key in ("raw_rel_path", "mask_rel_path", "image"):
            src = REPO_ROOT / e[rel_key]
            dst = temp_repo / e[rel_key]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    temp_manifest = temp_repo / "diffusion_manifest.json"
    temp_manifest.write_text(json.dumps(manifest_src), encoding="utf-8")

    # Sanity: valid copy loads cleanly
    loaded = verify_and_load_manifest(temp_manifest, temp_repo)
    assert len(loaded) == 40

    # Tamper one byte of the first raw PNG
    tampered_raw = temp_repo / manifest_src["validated_edits"][0]["raw_rel_path"]
    raw_bytes = bytearray(tampered_raw.read_bytes())
    raw_bytes[-10] ^= 0xFF
    tampered_raw.write_bytes(bytes(raw_bytes))

    with pytest.raises(ValueError, match="mismatch"):
        verify_and_load_manifest(temp_manifest, temp_repo)


def test_phase3a1_seed_derivation_parity():
    # results_v2/phase3a_1/benchmark.json stores master_seed=3100 and tampered_manifest with attack_seed per case
    p3a1 = json.loads((REPO_ROOT / "results_v2" / "phase3a_1" / "benchmark.json").read_text(encoding="utf-8"))
    assert p3a1["master_seed"] == MASTER_SEED
    loc_entries = [m for m in p3a1["tampered_manifest"] if m["kind"] == "localized"]
    assert len(loc_entries) == 7000
    for entry in loc_entries[:100]:
        regen_seed = _derived_seed(
            MASTER_SEED,
            entry["image_index"],
            entry["family"],
            entry["size"],
            entry["repeat"],
        )
        assert regen_seed == entry["attack_seed"]

