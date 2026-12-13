"""Generate diffusion inpainting edits for the Phase 3b corpus subset.

Must run in an isolated `.venv_diff` containing only:
torch (CPU), diffusers, transformers, accelerate, safetensors, pillow, numpy,
plus the Python standard library. Do NOT import qsf2, cv2, qiskit, or scipy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROMPTS = [
    "a realistic photo",
    "a different object",
    "empty background",
]
MASK_SIZES = [64, 128]
IMG_SIZE = 256
SD_SIZE = 512
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7.5
DEFAULT_SEED_BASE = 5100
DEFAULT_OUT = "results_v2/benchmark/diffusion"
MANIFEST_REL = "results_v2/phase0/dataset_hashes.json"

SUBSET_COUNTS = {
    "celeba": 8,
    "coco": 8,
    "documents": 4,
}

CSV_FIELDS = [
    "image",
    "domain",
    "filename",
    "size",
    "rect",
    "prompt",
    "seed",
    "seconds",
    "steps",
    "guidance",
    "model_path",
    "torch_version",
    "diffusers_version",
    "raw_path",
    "mask_path",
]


def _derive_seed(*parts: Any) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def load_corpus_subset(repo_root: Path, manifest_rel: str = MANIFEST_REL) -> list[dict[str, Any]]:
    """Read results_v2/phase0/dataset_hashes.json and return the 20-image Phase 3b subset."""
    manifest_path = repo_root / manifest_rel
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data["entries"]

    by_domain: dict[str, list[dict[str, Any]]] = {"celeba": [], "coco": [], "documents": []}
    for e in entries:
        dom = e["dataset"]
        if dom in by_domain:
            by_domain[dom].append(e)

    subset: list[dict[str, Any]] = []
    for dom in ("celeba", "coco", "documents"):
        by_domain[dom].sort(key=lambda x: x["filename"])
        need = SUBSET_COUNTS[dom]
        picked = by_domain[dom][:need]
        if len(picked) != need:
            raise RuntimeError(f"Expected {need} images for {dom}, found {len(picked)}")
        subset.extend(picked)
    return subset


def make_mask_and_prompt(seed_base: int, rel_path: str, size: int) -> tuple[tuple[int, int, int, int], np.ndarray, str, int]:
    """Deterministically generate (x0, y0, x1, y1), 256x256 uint8 mask (0/255), prompt, and edit seed."""
    if size <= 0 or size > IMG_SIZE:
        raise ValueError(f"Invalid mask size {size}")
    rng_seed = _derive_seed(seed_base, rel_path, size)
    rng = np.random.default_rng(rng_seed)
    max_pos = IMG_SIZE - size
    x0 = int(rng.integers(0, max_pos + 1))
    y0 = int(rng.integers(0, max_pos + 1))
    x1 = x0 + size
    y1 = y0 + size

    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255

    prompt_idx = int(rng.integers(0, len(PROMPTS)))
    prompt = PROMPTS[prompt_idx]
    edit_seed = int(rng.integers(1, 2**31 - 1))
    return (x0, y0, x1, y1), mask, prompt, edit_seed


class _StubResult:
    def __init__(self, image: Image.Image) -> None:
        self.images = [image]


class _StubInpaintPipeline:
    """Deterministic offline stub mimicking StableDiffusionInpaintPipeline for unit tests."""

    def __init__(self) -> None:
        self.call_count = 0

    def __call__(
        self,
        prompt: str,
        image: Image.Image,
        mask_image: Image.Image,
        num_inference_steps: int = NUM_INFERENCE_STEPS,
        guidance_scale: float = GUIDANCE_SCALE,
        generator: Any = None,
    ) -> _StubResult:
        self.call_count += 1
        img_arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        mask_arr = np.asarray(mask_image.convert("L"), dtype=np.uint8) > 127
        seed = _derive_seed("stub", prompt, num_inference_steps, guidance_scale, self.call_count)
        rng = np.random.default_rng(seed)
        noise = rng.integers(0, 256, size=img_arr.shape, dtype=np.uint8)
        img_arr[mask_arr] = noise[mask_arr]
        return _StubResult(Image.fromarray(img_arr, mode="RGB"))


def _build_pipeline(model_path: str, stub: bool, threads: int) -> tuple[Any, str, str, Any]:
    if stub:
        return _StubInpaintPipeline(), "stub", "stub", None

    import torch
    from diffusers import StableDiffusionInpaintPipeline

    torch.set_num_threads(threads)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        safety_checker=None,
    )
    pipe = pipe.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    return pipe, str(torch.__version__), str(__import__("diffusers").__version__), torch


def _save_no_overwrite(img: Image.Image, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def run_generation(
    *,
    repo_root: Path,
    model_path: str,
    out_dir: Path,
    seed_base: int = DEFAULT_SEED_BASE,
    probe: bool = False,
    limit: int | None = None,
    stub: bool = False,
    threads: int | None = None,
) -> dict[str, Any]:
    subset = load_corpus_subset(repo_root)
    n_threads = threads if threads is not None and threads > 0 else (os.cpu_count() or 1)

    raw_dir = out_dir / "raw"
    mask_dir = out_dir / "mask"
    raw_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "edits_index.csv"

    # Build edit plan (20 images x 2 sizes = 40 edits)
    plan: list[dict[str, Any]] = []
    for entry in subset:
        dom = entry["dataset"]
        idx_stem = Path(entry["filename"]).stem
        rel_path = entry["rel_path"]
        for size in MASK_SIZES:
            tag = f"{dom}_{idx_stem}_{size}"
            raw_path = raw_dir / f"{tag}.png"
            mask_path = mask_dir / f"{tag}.png"
            rect, mask_arr, prompt, edit_seed = make_mask_and_prompt(seed_base, rel_path, size)
            plan.append(
                {
                    "tag": tag,
                    "rel_path": rel_path,
                    "domain": dom,
                    "filename": entry["filename"],
                    "size": size,
                    "rect": rect,
                    "mask_arr": mask_arr,
                    "prompt": prompt,
                    "edit_seed": edit_seed,
                    "raw_path": raw_path,
                    "mask_path": mask_path,
                }
            )

    # Filter already completed edits (resumable), refusing partial state overwrite
    pending: list[dict[str, Any]] = []
    skipped = 0
    for item in plan:
        raw_exists = item["raw_path"].exists()
        mask_exists = item["mask_path"].exists()
        if raw_exists and mask_exists:
            skipped += 1
        elif raw_exists or mask_exists:
            existing = item["raw_path"] if raw_exists else item["mask_path"]
            raise FileExistsError(f"Partial edit exists without pair; refusing to overwrite: {existing}")
        else:
            pending.append(item)

    if probe:
        pending = pending[:1]
    elif limit is not None:
        pending = pending[: max(0, limit)]

    if not pending:
        print(f"No pending edits (skipped={skipped}, total={len(plan)}).")
        return {"generated": 0, "skipped": skipped, "total_plan": len(plan), "csv_path": str(csv_path)}

    pipe, torch_ver, diffusers_ver, torch_mod = _build_pipeline(model_path, stub=stub, threads=n_threads)

    write_header = not csv_path.exists()
    durations: list[float] = []
    total_pending = len(pending)

    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
            f.flush()

        for i, item in enumerate(pending, start=1):
            t0 = time.perf_counter()
            src_img = Image.open(repo_root / item["rel_path"]).convert("L")
            rgb_512 = src_img.convert("RGB").resize((SD_SIZE, SD_SIZE), resample=Image.Resampling.BICUBIC)
            mask_256_img = Image.fromarray(item["mask_arr"], mode="L")
            mask_512 = mask_256_img.resize((SD_SIZE, SD_SIZE), resample=Image.Resampling.NEAREST)

            gen = None if stub else torch_mod.Generator("cpu").manual_seed(item["edit_seed"])
            out_512 = pipe(
                prompt=item["prompt"],
                image=rgb_512,
                mask_image=mask_512,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=gen,
            ).images[0]

            out_256_l = out_512.resize((IMG_SIZE, IMG_SIZE), resample=Image.Resampling.BOX).convert("L")
            _save_no_overwrite(out_256_l, item["raw_path"])
            _save_no_overwrite(mask_256_img, item["mask_path"])

            elapsed = time.perf_counter() - t0
            durations.append(elapsed)
            mean_sec = sum(durations) / len(durations)
            eta_sec = mean_sec * (total_pending - i)

            x0, y0, x1, y1 = item["rect"]
            row = {
                "image": item["rel_path"],
                "domain": item["domain"],
                "filename": item["filename"],
                "size": item["size"],
                "rect": f"{x0},{y0},{x1},{y1}",
                "prompt": item["prompt"],
                "seed": item["edit_seed"],
                "seconds": f"{elapsed:.4f}",
                "steps": NUM_INFERENCE_STEPS,
                "guidance": GUIDANCE_SCALE,
                "model_path": model_path,
                "torch_version": torch_ver,
                "diffusers_version": diffusers_ver,
                "raw_path": f"raw/{item['tag']}.png",
                "mask_path": f"mask/{item['tag']}.png",
            }
            writer.writerow(row)
            f.flush()

            if probe:
                print(f"PROBE {item['tag']} seconds={elapsed:.4f}")
            else:
                print(f"[{i}/{total_pending}] {item['tag']} | {elapsed:.2f}s | ETA {eta_sec:.1f}s")

    return {
        "generated": len(pending),
        "skipped": skipped,
        "total_plan": len(plan),
        "csv_path": str(csv_path),
        "seconds": durations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diffusion inpainting edits for Phase 3b.")
    parser.add_argument("--model-path", required=True, help="Local folder of stable-diffusion-inpainting")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output directory (default: results_v2/benchmark/diffusion)")
    parser.add_argument("--probe", action="store_true", help="Generate exactly one edit, print seconds, exit")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of pending edits to generate")
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE, help="Base seed (default: 5100)")
    parser.add_argument("--stub", action="store_true", help="Use fake offline stub pipeline for tests")
    parser.add_argument("--threads", type=int, default=None, help="Torch CPU threads (default: all cores)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir

    run_generation(
        repo_root=repo_root,
        model_path=args.model_path,
        out_dir=out_dir,
        seed_base=args.seed_base,
        probe=args.probe,
        limit=args.limit,
        stub=args.stub,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()

