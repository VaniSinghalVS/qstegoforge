"""Ingest and validate generated diffusion edits (runs in main .venv)."""

from __future__ import annotations

import argparse
import csv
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
from phase3b.generate_edits import DEFAULT_OUT, DEFAULT_SEED_BASE, IMG_SIZE, MASK_SIZES, load_corpus_subset


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_rect(rect_str: str) -> tuple[int, int, int, int]:
    parts = [int(x.strip()) for x in rect_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 integers in rect, got {rect_str!r}")
    x0, y0, x1, y1 = parts
    if not (0 <= x0 < x1 <= IMG_SIZE and 0 <= y0 < y1 <= IMG_SIZE):
        raise ValueError(f"Rect out of bounds: {parts}")
    return x0, y0, x1, y1


def ingest_edits(
    *,
    in_dir: Path,
    out_json: str = "results_v2/phase3b/diffusion_manifest.json",
    seed_base: int = DEFAULT_SEED_BASE,
) -> dict[str, Any]:
    verify_locked.verify_locked()

    subset = load_corpus_subset(REPO_ROOT)
    expected_tags: list[dict[str, Any]] = []
    for entry in subset:
        dom = entry["dataset"]
        stem = Path(entry["filename"]).stem
        for size in MASK_SIZES:
            expected_tags.append(
                {
                    "tag": f"{dom}_{stem}_{size}",
                    "image": entry["rel_path"],
                    "domain": dom,
                    "filename": entry["filename"],
                    "size": size,
                }
            )

    csv_path = in_dir / "edits_index.csv"
    csv_rows: list[dict[str, Any]] = []
    csv_by_tag: dict[str, dict[str, Any]] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                csv_rows.append(dict(row))
                stem = Path(row["filename"]).stem
                tag = f"{row['domain']}_{stem}_{int(row['size'])}"
                csv_by_tag[tag] = dict(row)

    validated_edits: list[dict[str, Any]] = []
    missing_edits: list[dict[str, Any]] = []
    validation_errors: list[dict[str, Any]] = []
    seconds_list: list[float] = []

    for exp in expected_tags:
        tag = exp["tag"]
        raw_path = in_dir / "raw" / f"{tag}.png"
        mask_path = in_dir / "mask" / f"{tag}.png"
        row = csv_by_tag.get(tag)

        missing_parts: list[str] = []
        if not raw_path.exists():
            missing_parts.append(str(raw_path.relative_to(REPO_ROOT)).replace("\\", "/"))
        if not mask_path.exists():
            missing_parts.append(str(mask_path.relative_to(REPO_ROOT)).replace("\\", "/"))
        if row is None:
            missing_parts.append("edits_index.csv row")

        if missing_parts:
            missing_edits.append({"tag": tag, "image": exp["image"], "size": exp["size"], "missing": missing_parts})
            continue

        try:
            raw_img = Image.open(raw_path)
            mask_img = Image.open(mask_path)
            if raw_img.mode != "L" or raw_img.size != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"raw must be {IMG_SIZE}x{IMG_SIZE} 'L', got mode={raw_img.mode}, size={raw_img.size}")
            if mask_img.mode != "L" or mask_img.size != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"mask must be {IMG_SIZE}x{IMG_SIZE} 'L', got mode={mask_img.mode}, size={mask_img.size}")

            raw_arr = np.asarray(raw_img, dtype=np.uint8)
            mask_arr = np.asarray(mask_img, dtype=np.uint8)
            if raw_arr.shape != (IMG_SIZE, IMG_SIZE) or raw_arr.dtype != np.uint8:
                raise ValueError(f"raw array invalid: {raw_arr.shape}/{raw_arr.dtype}")
            if mask_arr.shape != (IMG_SIZE, IMG_SIZE) or mask_arr.dtype != np.uint8:
                raise ValueError(f"mask array invalid: {mask_arr.shape}/{mask_arr.dtype}")

            x0, y0, x1, y1 = _parse_rect(row["rect"])
            expected_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            expected_mask[y0:y1, x0:x1] = 255
            if not np.array_equal(mask_arr, expected_mask):
                raise ValueError(f"mask pixels do not match CSV rect {row['rect']}")

            sec = float(row["seconds"])
            seconds_list.append(sec)

            validated_edits.append(
                {
                    "tag": tag,
                    "image": row["image"],
                    "domain": row["domain"],
                    "filename": row["filename"],
                    "size": int(row["size"]),
                    "rect": [x0, y0, x1, y1],
                    "prompt": row["prompt"],
                    "seed": int(row["seed"]),
                    "seconds": sec,
                    "steps": int(row["steps"]),
                    "guidance": float(row["guidance"]),
                    "model_path": row["model_path"],
                    "torch_version": row["torch_version"],
                    "diffusers_version": row["diffusers_version"],
                    "raw_rel_path": str(raw_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "mask_rel_path": str(mask_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "raw_file_sha256": _sha256_bytes(raw_path.read_bytes()),
                    "raw_pixel_sha256": _sha256_bytes(raw_arr.tobytes()),
                    "mask_file_sha256": _sha256_bytes(mask_path.read_bytes()),
                    "mask_pixel_sha256": _sha256_bytes(mask_arr.tobytes()),
                }
            )
        except Exception as exc:
            validation_errors.append({"tag": tag, "error": str(exc)})

    seconds_summary: dict[str, Any] = {
        "count": len(seconds_list),
        "total_seconds": float(sum(seconds_list)) if seconds_list else 0.0,
        "mean_seconds": float(np.mean(seconds_list)) if seconds_list else None,
        "sd_seconds": float(np.std(seconds_list, ddof=1)) if len(seconds_list) > 1 else None,
        "min_seconds": float(np.min(seconds_list)) if seconds_list else None,
        "max_seconds": float(np.max(seconds_list)) if seconds_list else None,
    }

    manifest_doc = {
        "phase": "3b",
        "in_dir": str(in_dir.relative_to(REPO_ROOT)).replace("\\", "/") if in_dir.is_relative_to(REPO_ROOT) else str(in_dir),
        "expected_count": len(expected_tags),
        "validated_count": len(validated_edits),
        "missing_count": len(missing_edits),
        "validation_error_count": len(validation_errors),
        "seconds_summary": seconds_summary,
        "missing_edits": missing_edits,
        "validation_errors": validation_errors,
        "csv_rows": csv_rows,
        "validated_edits": validated_edits,
    }

    io_utils.write_json(
        out_json,
        manifest_doc,
        overwrite=True,
        seed=seed_base,
        mode="diffusion",
    )
    return manifest_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and validate Phase 3b diffusion edits.")
    parser.add_argument("--in", dest="in_dir", default=DEFAULT_OUT, help="Diffusion output folder")
    parser.add_argument("--out", default="results_v2/phase3b/diffusion_manifest.json", help="Output JSON path under results_v2/")
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    args = parser.parse_args()

    in_path = Path(args.in_dir)
    if not in_path.is_absolute():
        in_path = REPO_ROOT / in_path

    doc = ingest_edits(in_dir=in_path, out_json=args.out, seed_base=args.seed_base)
    print(
        f"INGEST_DONE expected={doc['expected_count']} validated={doc['validated_count']} "
        f"missing={doc['missing_count']} errors={doc['validation_error_count']}"
    )
    if doc["missing_count"] > 0 or doc["validation_error_count"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

