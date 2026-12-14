"""Phase 7 Task 3: Logical & transpiled resource analysis + quantum vs classical timing for A3 (d=32)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import transpile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import io_utils
import verify_locked
from phase7.run_equivalence import _load_smoke_images
from qsf2.a3 import _msg_A3, embed_A3, verify_A3
from qsf2.a3_quantum import embed_A3_quantum, verify_A3_quantum
from qsf2.crypto import sig_keygen, sig_sign
from qsf2.hybrid import _derive_subseed, _encode_framing, global_digest_masked
from qsf2.hybrid_a2 import VARIANT_A2_ID
from qsf2.quantum import TOTAL_QUBITS, build_neqr_block_circuit
from qsf2.sweep import CRED_STREAM_BITS, _cached_sites_and_mask, block_digests_masked_s, sweep_config

SEED_BASE = 9900
BASIS_GATES = ["cx", "rz", "sx", "x"]
TRANSPILE_SEED = 9910


def _summarize_int(vals: list[int | float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    return {
        "per_block_mean": mean_v,
        "per_block_min": float(np.min(arr)),
        "per_block_max": float(np.max(arr)),
        "image_total_256_blocks_computed": float(mean_v * 256.0),
        "image_total_note": "Computed by code as per_block_mean * 256 from sampled blocks",
    }


def main() -> None:
    verify_locked.verify_locked()

    smoke = _load_smoke_images()
    pk, sk = sig_keygen(seed=SEED_BASE + 1)
    d = 32
    s = 16
    cfg = sweep_config(s, d)
    c = cfg["c"]
    sites, site_mask = _cached_sites_and_mask(s, d)

    rng = np.random.default_rng(SEED_BASE + 2)
    sampled_blocks: list[dict[str, Any]] = []

    for idx, item in enumerate(smoke):
        img = item["img"]
        b = int(rng.integers(0, cfg["n_blocks"]))
        by, bx = divmod(b, 16)
        blk = img[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16]

        b_digests = block_digests_masked_s(img, site_mask, s, cfg["d_bytes"])
        table_bytes = b"".join(b_digests)
        global_d = global_digest_masked(img, site_mask)
        sig = sig_sign(sk, _msg_A3(s, d, table_bytes, global_d), seed=_derive_subseed(SEED_BASE + 100 + idx, b"A3-sign"))
        cred_bytes = _encode_framing(VARIANT_A2_ID) + sig
        cred_bits = np.unpackbits(np.frombuffer(cred_bytes, dtype=np.uint8), bitorder="big")
        cred_padded = np.zeros(cfg["n_blocks"] * c, dtype=np.uint8)
        cred_padded[:CRED_STREAM_BITS] = cred_bits

        own_bits = np.unpackbits(np.frombuffer(b_digests[b], dtype=np.uint8), bitorder="big")
        target_bits = np.concatenate([own_bits, cred_padded[b * c : (b + 1) * c]])

        flip_sites = [
            int(off)
            for off, bit in zip(sites[b], target_bits)
            if (int(blk[int(off) // 16, int(off) % 16]) & 1) != (int(bit) & 1)
        ]

        qc, _, _ = build_neqr_block_circuit(blk, flip_sites=flip_sites)
        logical_counts = {str(k): int(v) for k, v in qc.count_ops().items()}
        logical_total_gates = int(sum(logical_counts.values()))
        logical_depth = int(qc.depth())

        transpiled_info: dict[str, Any] = {}
        for opt_lvl in (0, 1):
            t0 = time.perf_counter()
            qt = transpile(
                qc,
                basis_gates=BASIS_GATES,
                coupling_map=None,
                optimization_level=opt_lvl,
                seed_transpiler=TRANSPILE_SEED,
            )
            t_sec = float(time.perf_counter() - t0)
            t_counts = {str(k): int(v) for k, v in qt.count_ops().items()}
            transpiled_info[f"opt_{opt_lvl}"] = {
                "cx_count": int(t_counts.get("cx", 0)),
                "total_gates": int(sum(t_counts.values())),
                "gate_counts": t_counts,
                "depth": int(qt.depth()),
                "transpile_seconds": t_sec,
            }

        sampled_blocks.append(
            {
                "image": item["name"],
                "block_index": b,
                "flip_sites_count": len(flip_sites),
                "logical": {
                    "qubits": int(qc.num_qubits),
                    "mcx_count": int(logical_counts.get("mcx", 0)),
                    "total_gates": logical_total_gates,
                    "gate_counts": logical_counts,
                    "depth": logical_depth,
                },
                "transpiled": transpiled_info,
            }
        )
        print(
            f"[RES block {item['name']:18s} b={b:3d}] mcx={logical_counts.get('mcx',0)} "
            f"opt0_cx={transpiled_info['opt_0']['cx_count']} opt1_cx={transpiled_info['opt_1']['cx_count']}",
            flush=True,
        )

    # Wall-clock timing comparison on the 4 smoke images at d=32
    timing_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(smoke):
        img = item["img"]
        seed_emb = SEED_BASE + 200 + idx

        t0 = time.perf_counter()
        rc = embed_A3(img, 16, d, sk, seed=seed_emb)
        t_emb_c = float(time.perf_counter() - t0)

        t1 = time.perf_counter()
        rq = embed_A3_quantum(img, d, sk, seed=seed_emb)
        t_emb_q = float(time.perf_counter() - t1)

        t2 = time.perf_counter()
        _ = verify_A3(rc["watermarked"], 16, d, pk)
        t_ver_c = float(time.perf_counter() - t2)

        t3 = time.perf_counter()
        _ = verify_A3_quantum(rq["watermarked"], d, pk)
        t_ver_q = float(time.perf_counter() - t3)

        timing_rows.append(
            {
                "image": item["name"],
                "classical_embed_sec": t_emb_c,
                "quantum_embed_sec": t_emb_q,
                "embed_ratio_q_over_c": float(t_emb_q / t_emb_c),
                "classical_verify_sec": t_ver_c,
                "quantum_verify_sec": t_ver_q,
                "verify_ratio_q_over_c": float(t_ver_q / t_ver_c),
            }
        )
        print(
            f"[TIMING {item['name']:18s}] emb: {t_emb_q:.2f}s vs {t_emb_c:.4f}s ({t_emb_q/t_emb_c:.1f}x) | "
            f"ver: {t_ver_q:.2f}s vs {t_ver_c:.4f}s ({t_ver_q/t_ver_c:.1f}x)",
            flush=True,
        )

    sv_bytes = (1 << TOTAL_QUBITS) * np.dtype(np.complex128).itemsize

    agg = {
        "logical_mcx": _summarize_int([r["logical"]["mcx_count"] for r in sampled_blocks]),
        "logical_total_gates": _summarize_int([r["logical"]["total_gates"] for r in sampled_blocks]),
        "logical_depth": _summarize_int([r["logical"]["depth"] for r in sampled_blocks]),
        "transpiled_opt_0_cx": _summarize_int([r["transpiled"]["opt_0"]["cx_count"] for r in sampled_blocks]),
        "transpiled_opt_0_total_gates": _summarize_int([r["transpiled"]["opt_0"]["total_gates"] for r in sampled_blocks]),
        "transpiled_opt_0_depth": _summarize_int([r["transpiled"]["opt_0"]["depth"] for r in sampled_blocks]),
        "transpiled_opt_1_cx": _summarize_int([r["transpiled"]["opt_1"]["cx_count"] for r in sampled_blocks]),
        "transpiled_opt_1_total_gates": _summarize_int([r["transpiled"]["opt_1"]["total_gates"] for r in sampled_blocks]),
        "transpiled_opt_1_depth": _summarize_int([r["transpiled"]["opt_1"]["depth"] for r in sampled_blocks]),
    }

    doc = {
        "phase": "7",
        "claim_boundary": "Representation and equivalence study only; flip decisions are classical; no quantum advantage claimed or implied.",
        "seed_base": SEED_BASE,
        "transpile_options": {
            "basis_gates": BASIS_GATES,
            "coupling_map": "all-to-all (None)",
            "optimization_levels": [0, 1],
            "seed_transpiler": TRANSPILE_SEED,
        },
        "memory": {
            "qubits_per_block": TOTAL_QUBITS,
            "statevector_amplitudes": 1 << TOTAL_QUBITS,
            "dtype": "complex128",
            "bytes_per_amplitude": int(np.dtype(np.complex128).itemsize),
            "statevector_bytes_per_block": int(sv_bytes),
            "statevector_mib_per_block": float(sv_bytes / (1024.0 * 1024.0)),
        },
        "sampled_blocks": sampled_blocks,
        "image_totals_256_blocks": agg,
        "timing_per_image_d32": {
            "rows": timing_rows,
            "quantum_embed_mean_sec": float(np.mean([r["quantum_embed_sec"] for r in timing_rows])),
            "classical_embed_mean_sec": float(np.mean([r["classical_embed_sec"] for r in timing_rows])),
            "embed_ratio_mean": float(np.mean([r["embed_ratio_q_over_c"] for r in timing_rows])),
            "quantum_verify_mean_sec": float(np.mean([r["quantum_verify_sec"] for r in timing_rows])),
            "classical_verify_mean_sec": float(np.mean([r["classical_verify_sec"] for r in timing_rows])),
            "verify_ratio_mean": float(np.mean([r["verify_ratio_q_over_c"] for r in timing_rows])),
        },
    }
    io_utils.write_json("results_v2/phase7/resources.json", doc, overwrite=True, seed=SEED_BASE, mode="quantum")
    print("PHASE_7_RESOURCES_DONE", flush=True)


if __name__ == "__main__":
    main()

