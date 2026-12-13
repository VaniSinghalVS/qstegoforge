"""Phase 3a runner: classical-only tamper & benign-control benchmark on all 50 images."""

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

from dataclasses import dataclass

from io_utils import code_fingerprint, write_json
from qsf2.attacks import (
    attack_blackout,
    attack_copy_move,
    attack_splice,
    attack_telea_inpaint,
    control_gaussian_noise,
    control_jpeg,
    control_lsb_noise,
    control_lsb_strip,
    control_resize_bilinear,
)
from qsf2.crypto import (
    BLOCK,
    IMG,
    N_BLOCKS,
    PAYLOAD_BITS_PER_BLOCK,
    SUBDIGEST_BITS,
    block_payload_bits,
    block_sites,
    decrypt_payload,
    encrypt_payload,
    global_digest,
    kem_decaps,
    kem_encaps,
    kem_keygen,
)
from qsf2.metrics import (
    block_coords_list,
    block_ground_truth,
    confusion_and_scores,
    expand_blocks_to_pixels,
    pixel_ground_truth,
    wilson_ci,
)
from verify_locked import verify_locked

BLOCKS_PER_SIDE = IMG // BLOCK


@dataclass(frozen=True)
class _EmbedOut:
    watermarked: np.ndarray
    ct: bytes


@dataclass(frozen=True)
class _VerifyOut:
    authentic_global: bool
    authentic_strict: bool
    tamper_map: np.ndarray
    n_flagged: int
    dbit_mismatch_total: int


def embed_classical(img: np.ndarray, ek: bytes, seed: int) -> _EmbedOut:
    """Classical embed path matching qsf2.scheme.embed(..., mode='classical') without importing qiskit."""
    ct, K = kem_encaps(ek, seed=seed)
    cipher_bits = encrypt_payload(block_payload_bits(img), K)
    wm = img.copy()
    for by in range(BLOCKS_PER_SIDE):
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        for bx in range(BLOCKS_PER_SIDE):
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            b = by * BLOCKS_PER_SIDE + bx
            blk = wm[y0:y1, x0:x1]
            for idx, site in enumerate(block_sites(K, b)):
                r, c = divmod(int(site), BLOCK)
                blk[r, c] = np.uint8((int(blk[r, c]) & 0xFE) | (int(cipher_bits[b, idx]) & 1))
    return _EmbedOut(watermarked=wm, ct=ct)


def verify_classical(img: np.ndarray, dk: bytes, ct: bytes) -> _VerifyOut:
    """Classical verify path matching qsf2.scheme.verify(..., mode='classical') without importing qiskit."""
    K = kem_decaps(dk, ct)
    extracted = np.zeros((N_BLOCKS, PAYLOAD_BITS_PER_BLOCK), dtype=np.uint8)
    for by in range(BLOCKS_PER_SIDE):
        y0, y1 = by * BLOCK, (by + 1) * BLOCK
        for bx in range(BLOCKS_PER_SIDE):
            x0, x1 = bx * BLOCK, (bx + 1) * BLOCK
            b = by * BLOCKS_PER_SIDE + bx
            blk = img[y0:y1, x0:x1]
            for idx, site in enumerate(block_sites(K, b)):
                r, c = divmod(int(site), BLOCK)
                extracted[b, idx] = np.uint8(int(blk[r, c]) & 1)

    recovered = decrypt_payload(extracted, K)
    recomputed = block_payload_bits(img)
    d_recomp = global_digest(img)
    d_recov = np.packbits(recovered[:, SUBDIGEST_BITS], bitorder="big").tobytes()

    tamper_map = np.zeros((BLOCKS_PER_SIDE, BLOCKS_PER_SIDE), dtype=bool)
    dbit_mismatch_total = 0
    for by in range(BLOCKS_PER_SIDE):
        for bx in range(BLOCKS_PER_SIDE):
            b = by * BLOCKS_PER_SIDE + bx
            tamper_map[by, bx] = bool(np.any(recovered[b, :SUBDIGEST_BITS] != recomputed[b, :SUBDIGEST_BITS]))
            if recovered[b, SUBDIGEST_BITS] != recomputed[b, SUBDIGEST_BITS]:
                dbit_mismatch_total += 1
    n_flagged = int(np.sum(tamper_map))
    auth_global = d_recov == d_recomp
    return _VerifyOut(
        authentic_global=auth_global,
        authentic_strict=bool(auth_global and n_flagged == 0),
        tamper_map=tamper_map,
        n_flagged=n_flagged,
        dbit_mismatch_total=dbit_mismatch_total,
    )

PHASE3A_DIR = REPO_ROOT / "results_v2" / "phase3a"
IMAGES_SAVE_DIR = REPO_ROOT / "results_v2" / "benchmark" / "images"
MASTER_SEED = 3100


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gray_pil(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def keyed_rng(image_idx: int, attack_name: str, size_label: str, repeat: int) -> tuple[int, np.random.Generator]:
    digest = hashlib.sha3_256(
        f"{MASTER_SEED}|{image_idx}|{attack_name}|{size_label}|{repeat}".encode("utf-8")
    ).digest()
    seed_int = int.from_bytes(digest[:8], "big")
    return seed_int, np.random.default_rng(seed_int)


def aggregate_localized(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(rows)
    non_empty = [r for r in rows if not r["empty_gt"]]
    n_empty = n_total - len(non_empty)
    n_eval = len(non_empty)
    if n_eval == 0:
        return {
            "n_cases": n_total,
            "n_empty_gt": n_empty,
            "n_evaluated": 0,
            "detection_rate": None,
            "false_accept_rate": None,
            "exact_equality_rate": None,
            "mean_block_f1": None,
            "mean_pixel_iou": None,
        }
    k_det = sum(1 for r in non_empty if r["authentic_global"] is False)
    k_fa = sum(1 for r in non_empty if r["authentic_global"] is True)
    k_eq = sum(1 for r in non_empty if r["exact_equality"] is True)
    return {
        "n_cases": n_total,
        "n_empty_gt": n_empty,
        "n_evaluated": n_eval,
        "detection_rate": wilson_ci(k_det, n_eval),
        "false_accept_rate": wilson_ci(k_fa, n_eval),
        "exact_equality_rate": wilson_ci(k_eq, n_eval),
        "mean_block_f1": float(np.mean([r["block_metrics"]["f1"] for r in non_empty])),
        "mean_pixel_iou": float(np.mean([r["pixel_metrics"]["iou"] for r in non_empty])),
    }


def main() -> int:
    n_locked = verify_locked()
    print(f"[verify_locked] OK: {n_locked} hashes verified.")

    ds_hashes = json.loads((REPO_ROOT / "results_v2" / "phase0" / "dataset_hashes.json").read_text(encoding="utf-8"))
    entries = ds_hashes["entries"]
    assert len(entries) == 50

    IMAGES_SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Load all 50 images with PIL and record file + pixel SHA-256
    corpus = []
    first_of_domain_seen = set()
    for idx, e in enumerate(entries):
        p = REPO_ROOT / e["rel_path"]
        arr = load_gray_pil(p)
        f_sha = sha256_file(p)
        p_sha = hashlib.sha256(arr.tobytes()).hexdigest()
        is_first_of_domain = e["dataset"] not in first_of_domain_seen
        if is_first_of_domain:
            first_of_domain_seen.add(e["dataset"])
        corpus.append({
            "index": idx,
            "domain": e["dataset"],
            "filename": e["filename"],
            "name": f"{e['dataset']}/{e['filename']}",
            "rel_path": e["rel_path"],
            "file_sha256": f_sha,
            "pixel_sha256": p_sha,
            "is_first_of_domain": is_first_of_domain,
            "orig": arr,
        })

    ek, dk = kem_keygen(seed=MASTER_SEED)

    # Embed all 50 images and verify clean watermarked images
    clean_rows = []
    for item in corpus:
        emb_seed = MASTER_SEED + item["index"]
        res = embed_classical(item["orig"], ek, seed=emb_seed)
        item["embed_seed"] = emb_seed
        item["wm"] = res.watermarked
        item["ct"] = res.ct

        if item["is_first_of_domain"]:
            out_png = IMAGES_SAVE_DIR / f"{item['domain']}_{item['filename']}_clean_wm.png"
            Image.fromarray(res.watermarked, mode="L").save(out_png)

        ver = verify_classical(res.watermarked, dk, res.ct)
        clean_rows.append({
            "image": item["name"],
            "domain": item["domain"],
            "embed_seed": emb_seed,
            "authentic_global": ver.authentic_global,
            "authentic_strict": ver.authentic_strict,
            "n_flagged": ver.n_flagged,
            "dbit_mismatch_total": ver.dbit_mismatch_total,
        })

    clean_fp_k = sum(1 for r in clean_rows if not r["authentic_strict"])
    clean_fp_ci = wilson_ci(clean_fp_k, len(clean_rows))
    print(f"[Clean 50] fp_k={clean_fp_k}/50, ci={clean_fp_ci}")

    # Localized attack specs (2 repeats per image)
    localized_specs = [
        ("blackout", "8", lambda img, rng, item, rep: attack_blackout(img, rng, 8)),
        ("blackout", "16", lambda img, rng, item, rep: attack_blackout(img, rng, 16)),
        ("blackout", "32", lambda img, rng, item, rep: attack_blackout(img, rng, 32)),
        ("blackout", "64", lambda img, rng, item, rep: attack_blackout(img, rng, 64)),
        ("copy_move", "16", lambda img, rng, item, rep: attack_copy_move(img, rng, 16)),
        ("copy_move", "32", lambda img, rng, item, rep: attack_copy_move(img, rng, 32)),
        ("copy_move", "64", lambda img, rng, item, rep: attack_copy_move(img, rng, 64)),
        ("splice", "16", lambda img, rng, item, rep: attack_splice(img, rng, 16, corpus[(item["index"] + 1 + rep) % len(corpus)]["orig"], corpus[(item["index"] + 1 + rep) % len(corpus)]["name"])),
        ("splice", "32", lambda img, rng, item, rep: attack_splice(img, rng, 32, corpus[(item["index"] + 1 + rep) % len(corpus)]["orig"], corpus[(item["index"] + 1 + rep) % len(corpus)]["name"])),
        ("splice", "64", lambda img, rng, item, rep: attack_splice(img, rng, 64, corpus[(item["index"] + 1 + rep) % len(corpus)]["orig"], corpus[(item["index"] + 1 + rep) % len(corpus)]["name"])),
        ("telea_inpaint", "16", lambda img, rng, item, rep: attack_telea_inpaint(img, rng, side=16, blob=False)),
        ("telea_inpaint", "32", lambda img, rng, item, rep: attack_telea_inpaint(img, rng, side=32, blob=False)),
        ("telea_inpaint", "64", lambda img, rng, item, rep: attack_telea_inpaint(img, rng, side=64, blob=False)),
        ("telea_inpaint", "blob", lambda img, rng, item, rep: attack_telea_inpaint(img, rng, blob=True)),
    ]

    localized_rows = []
    tampered_manifest = []
    non_exact_cases = []

    for item in corpus:
        for family, size_lbl, fn in localized_specs:
            for rep in range(2):
                rng_seed, rng = keyed_rng(item["index"], family, size_lbl, rep)
                atk, params = fn(item["wm"], rng, item, rep)
                atk_sha = hashlib.sha256(atk.tobytes()).hexdigest()

                saved_rel = None
                if item["is_first_of_domain"] and rep == 0:
                    out_png = IMAGES_SAVE_DIR / f"{item['domain']}_{item['filename']}_{family}_{size_lbl}_r0.png"
                    Image.fromarray(atk, mode="L").save(out_png)
                    saved_rel = out_png.relative_to(REPO_ROOT).as_posix()

                tampered_manifest.append({
                    "image": item["name"],
                    "kind": "localized",
                    "family": family,
                    "size": size_lbl,
                    "repeat": rep,
                    "rng_seed": rng_seed,
                    "pixel_sha256": atk_sha,
                    "saved_png": saved_rel,
                })

                pgt = pixel_ground_truth(item["wm"], atk)
                bgt = block_ground_truth(pgt)
                ver = verify_classical(atk, dk, item["ct"])

                gt_empty = not bool(np.any(bgt))
                if gt_empty:
                    localized_rows.append({
                        "image": item["name"],
                        "domain": item["domain"],
                        "family": family,
                        "size": size_lbl,
                        "repeat": rep,
                        "rng_seed": rng_seed,
                        "params": params,
                        "empty_gt": True,
                        "status": "no_content_change",
                        "authentic_global": ver.authentic_global,
                        "authentic_strict": ver.authentic_strict,
                        "n_flagged": ver.n_flagged,
                    })
                else:
                    b_metrics = confusion_and_scores(ver.tamper_map, bgt)
                    p_pred = expand_blocks_to_pixels(ver.tamper_map)
                    p_metrics = confusion_and_scores(p_pred, pgt)
                    exact_eq = bool(np.array_equal(ver.tamper_map, bgt))

                    row = {
                        "image": item["name"],
                        "domain": item["domain"],
                        "family": family,
                        "size": size_lbl,
                        "repeat": rep,
                        "rng_seed": rng_seed,
                        "params": params,
                        "empty_gt": False,
                        "authentic_global": ver.authentic_global,
                        "authentic_strict": ver.authentic_strict,
                        "n_flagged": ver.n_flagged,
                        "exact_equality": exact_eq,
                        "block_metrics": b_metrics,
                        "pixel_metrics": p_metrics,
                    }
                    localized_rows.append(row)
                    if not exact_eq:
                        non_exact_cases.append({
                            "image": item["name"],
                            "family": family,
                            "size": size_lbl,
                            "repeat": rep,
                            "flagged_blocks": block_coords_list(ver.tamper_map),
                            "gt_blocks": block_coords_list(bgt),
                        })

    # Controls (1 repeat per image)
    control_specs = [
        ("jpeg", "q95", lambda img, rng: control_jpeg(img, rng, 95)),
        ("jpeg", "q75", lambda img, rng: control_jpeg(img, rng, 75)),
        ("gaussian_noise", "sigma1", lambda img, rng: control_gaussian_noise(img, rng, 1.0)),
        ("gaussian_noise", "sigma4", lambda img, rng: control_gaussian_noise(img, rng, 4.0)),
        ("resize_bilinear", "128", lambda img, rng: control_resize_bilinear(img, rng, 128)),
        ("lsb_noise", "p0.01", lambda img, rng: control_lsb_noise(img, rng, 0.01)),
        ("lsb_noise", "p0.1", lambda img, rng: control_lsb_noise(img, rng, 0.1)),
        ("lsb_noise", "p0.5", lambda img, rng: control_lsb_noise(img, rng, 0.5)),
        ("lsb_strip", "all", lambda img, rng: control_lsb_strip(img, rng)),
    ]

    control_rows = []
    for item in corpus:
        for cname, cparam, cfn in control_specs:
            rng_seed, rng = keyed_rng(item["index"], cname, cparam, 0)
            atk, params = cfn(item["wm"], rng)
            atk_sha = hashlib.sha256(atk.tobytes()).hexdigest()

            saved_rel = None
            if item["is_first_of_domain"]:
                out_png = IMAGES_SAVE_DIR / f"{item['domain']}_{item['filename']}_ctrl_{cname}_{cparam}.png"
                Image.fromarray(atk, mode="L").save(out_png)
                saved_rel = out_png.relative_to(REPO_ROOT).as_posix()

            tampered_manifest.append({
                "image": item["name"],
                "kind": "control",
                "family": cname,
                "size": cparam,
                "repeat": 0,
                "rng_seed": rng_seed,
                "pixel_sha256": atk_sha,
                "saved_png": saved_rel,
            })

            pgt = pixel_ground_truth(item["wm"], atk)
            content_changed = bool(np.any(pgt))
            ver = verify_classical(atk, dk, item["ct"])
            control_rows.append({
                "image": item["name"],
                "domain": item["domain"],
                "control": cname,
                "param": cparam,
                "content_changed_bits1_7": content_changed,
                "authentic_global": ver.authentic_global,
                "authentic_strict": ver.authentic_strict,
                "flagged_fraction": ver.n_flagged / 256.0,
                "n_flagged": ver.n_flagged,
                "dbit_mismatch_total": ver.dbit_mismatch_total,
            })

    # Aggregations
    by_family_size = {}
    for family, size_lbl, _ in localized_specs:
        sub = [r for r in localized_rows if r["family"] == family and r["size"] == size_lbl]
        by_family_size[f"{family}_{size_lbl}"] = aggregate_localized(sub)

    by_family = {}
    for family in ["blackout", "copy_move", "splice", "telea_inpaint"]:
        by_family[family] = aggregate_localized([r for r in localized_rows if r["family"] == family])

    by_domain = {}
    for domain in ["celeba", "coco", "documents"]:
        by_domain[domain] = aggregate_localized([r for r in localized_rows if r["domain"] == domain])

    overall_localized = aggregate_localized(localized_rows)

    controls_summary = {}
    for cname, cparam, _ in control_specs:
        sub = [r for r in control_rows if r["control"] == cname and r["param"] == cparam]
        n = len(sub)
        controls_summary[f"{cname}_{cparam}"] = {
            "n": n,
            "content_changed_count": sum(1 for r in sub if r["content_changed_bits1_7"]),
            "authentic_global_rate": sum(1 for r in sub if r["authentic_global"]) / n,
            "authentic_strict_rate": sum(1 for r in sub if r["authentic_strict"]) / n,
            "mean_flagged_fraction": float(np.mean([r["flagged_fraction"] for r in sub])),
        }

    # Assert qiskit not imported anywhere in this run
    assert "qiskit" not in sys.modules and "qiskit_aer" not in sys.modules, "qiskit must not be imported in Phase 3a!"

    print("\n=== PER-FAMILY PER-SIZE TABLE ===")
    for k, agg in by_family_size.items():
        dr = agg["detection_rate"]
        fa = agg["false_accept_rate"]
        eq = agg["exact_equality_rate"]
        print(
            f"{k:22s} n={agg['n_cases']:3d} empty={agg['n_empty_gt']:2d} "
            f"det={dr['rate']:.4f}[{dr['ci_low']:.4f},{dr['ci_high']:.4f}] "
            f"fa={fa['rate']:.4f}[{fa['ci_low']:.4f},{fa['ci_high']:.4f}] "
            f"eq={eq['rate']:.4f}[{eq['ci_low']:.4f},{eq['ci_high']:.4f}] "
            f"blkF1={agg['mean_block_f1']:.4f} pixIoU={agg['mean_pixel_iou']:.4f}"
        )

    print("\n=== CONTROLS TABLE ===")
    for k, cs in controls_summary.items():
        print(
            f"{k:24s} n={cs['n']} chg={cs['content_changed_count']} "
            f"auth_glob={cs['authentic_global_rate']:.4f} auth_strict={cs['authentic_strict_rate']:.4f} "
            f"mean_flagged_frac={cs['mean_flagged_fraction']:.4f}"
        )

    print(f"\n[Non-exact non-empty cases] count={len(non_exact_cases)}")

    benchmark_obj = {
        "mode": "classical",
        "qiskit_in_sys_modules": "qiskit" in sys.modules,
        "master_seed": MASTER_SEED,
        "corpus": [
            {k: v for k, v in item.items() if k not in ("orig", "wm", "ct")}
            for item in corpus
        ],
        "clean_watermarked": {
            "n": len(clean_rows),
            "false_positive_ci": clean_fp_ci,
            "runs": clean_rows,
        },
        "localized_aggregates": {
            "overall": overall_localized,
            "by_family": by_family,
            "by_family_size": by_family_size,
            "by_domain": by_domain,
        },
        "non_exact_cases": non_exact_cases,
        "controls_summary": controls_summary,
        "tampered_image_manifest_count": len(tampered_manifest),
        "tampered_image_manifest": tampered_manifest,
    }
    write_json(PHASE3A_DIR / "benchmark.json", benchmark_obj, overwrite=False, seed=MASTER_SEED, mode="classical")

    fp = code_fingerprint()
    created_files = {
        "qsf2/attacks.py": sha256_file(REPO_ROOT / "qsf2/attacks.py"),
        "qsf2/metrics.py": sha256_file(REPO_ROOT / "qsf2/metrics.py"),
        "tests_v2/test_benchmark.py": sha256_file(REPO_ROOT / "tests_v2/test_benchmark.py"),
        "phase3a/run_phase3a.py": sha256_file(REPO_ROOT / "phase3a/run_phase3a.py"),
        "results_v2/phase3a/benchmark.json": sha256_file(PHASE3A_DIR / "benchmark.json"),
    }
    summary_obj = {
        "phase": "phase3a",
        "code_fingerprint": fp,
        "files_created": created_files,
        "files_modified": {},
        "clean_fp_ci": clean_fp_ci,
        "overall_localized": overall_localized,
        "by_family_size": by_family_size,
        "controls_summary": controls_summary,
        "non_exact_cases_count": len(non_exact_cases),
    }
    write_json(PHASE3A_DIR / "phase_summary.json", summary_obj, overwrite=False, seed=MASTER_SEED, mode="classical")
    print(f"[phase3a] Done! code_fingerprint={fp}")
    print(f"[phase_summary.json] {sha256_file(PHASE3A_DIR / 'phase_summary.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
