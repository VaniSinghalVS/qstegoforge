"""Block-wise 16-qubit NEQR quantum circuit encoding, embedding, and statevector decoding.

Classical-decision / quantum-execution boundary:
    The payload bits, site pixel offsets within each 16x16 block, and whether each
    site pixel's LSB (bit 0) must be flipped to match its target ciphertext bit are
    computed classically in ``qsf2.scheme``. ``qsf2.quantum`` encodes each 16x16
    grayscale block into a 16-qubit NEQR superposition (qubits 0..7 position,
    qubits 8..15 intensity, basis index = pos + 256 * intensity), applies native
    multi-controlled X (``mcx``) gates on intensity qubit 0 conditioned on the site
    positions whose LSB must flip, simulates the untranspiled circuit on
    ``AerSimulator(method="statevector")``, and strictly validates and decodes the
    256 basis-state amplitudes back into uint8 pixel values.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

BLOCK_SIZE = 16
POS_QUBITS = 8
INT_QUBITS = 8
TOTAL_QUBITS = POS_QUBITS + INT_QUBITS  # 16 qubits per 16x16 block
EXPECTED_AMPLITUDE = 1.0 / 16.0  # 1 / sqrt(256)
PROB_THRESHOLD = 1e-12
AMP_TOLERANCE = 1e-9

_STATEVECTOR_SIM = AerSimulator(method="statevector")


@dataclass(frozen=True)
class QuantumBlockStats:
    """Circuit and runtime statistics recorded for a single 16x16 NEQR block."""

    block_index: int
    qubits: int
    gate_counts: dict[str, int]
    depth: int
    wall_time_sec: float
    nonzero_states: int

    def to_dict(self) -> dict:
        return {
            "block_index": self.block_index,
            "qubits": self.qubits,
            "gate_counts": self.gate_counts,
            "depth": self.depth,
            "wall_time_sec": self.wall_time_sec,
            "nonzero_states": self.nonzero_states,
        }


def _validate_block(block: np.ndarray) -> np.ndarray:
    arr = np.asarray(block)
    if arr.ndim != 2 or arr.shape != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError(f"Expected ({BLOCK_SIZE}, {BLOCK_SIZE}) block, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise TypeError(f"Expected uint8 block dtype, got {arr.dtype}")
    return arr


def _apply_zero_controls(qc: QuantumCircuit, pos_reg: QuantumRegister, pos: int) -> list[int]:
    zero_bits = [i for i in range(POS_QUBITS) if not ((pos >> i) & 1)]
    for i in zero_bits:
        qc.x(pos_reg[i])
    return zero_bits


def build_neqr_block_circuit(
    block: np.ndarray,
    flip_sites: Sequence[int] | None = None,
) -> tuple[QuantumCircuit, QuantumRegister, QuantumRegister]:
    """Build an untranspiled 16-qubit NEQR circuit for a 16x16 uint8 block.

    Qubits 0..7 form ``pos`` and qubits 8..15 form ``intensity``, giving statevector
    basis index = pos + 256 * intensity. Zero-polarity position controls use X gates
    with native ``mcx`` (no decomposition or basis transpilation).
    """
    blk = _validate_block(block)
    pos_reg = QuantumRegister(POS_QUBITS, "pos")
    int_reg = QuantumRegister(INT_QUBITS, "intensity")
    qc = QuantumCircuit(pos_reg, int_reg)

    qc.h(pos_reg)

    pos_qubits = list(pos_reg)
    for row in range(BLOCK_SIZE):
        for col in range(BLOCK_SIZE):
            pos = row * BLOCK_SIZE + col
            val = int(blk[row, col])
            if val == 0:
                continue
            zero_bits = _apply_zero_controls(qc, pos_reg, pos)
            for k in range(INT_QUBITS):
                if (val >> k) & 1:
                    qc.mcx(pos_qubits, int_reg[k])
            for i in zero_bits:
                qc.x(pos_reg[i])

    if flip_sites:
        for site in flip_sites:
            pos = int(site)
            if not (0 <= pos < BLOCK_SIZE * BLOCK_SIZE):
                raise ValueError(f"Site offset must be in [0, 256), got {pos}")
            zero_bits = _apply_zero_controls(qc, pos_reg, pos)
            qc.mcx(pos_qubits, int_reg[0])
            for i in zero_bits:
                qc.x(pos_reg[i])

    return qc, pos_reg, int_reg


def simulate_and_decode_neqr(
    qc: QuantumCircuit,
    block_index: int,
    build_start_time: float,
) -> tuple[np.ndarray, QuantumBlockStats]:
    """Execute NEQR circuit on AerSimulator(method='statevector') and decode pixels.

    Strictly requires exactly 256 nonzero basis states (|amp|^2 > 1e-12), one per
    position 0..255, each with |amp| within 1e-9 of 1/16.
    """
    depth_untranspiled = int(qc.depth())
    gate_counts = {str(k): int(v) for k, v in qc.count_ops().items()}

    qc_run = qc.copy()
    qc_run.save_statevector()
    result = _STATEVECTOR_SIM.run(qc_run).result()
    sv = np.asarray(result.get_statevector(qc_run))

    probs = np.abs(sv) ** 2
    nz_indices = np.flatnonzero(probs > PROB_THRESHOLD)
    if len(nz_indices) != BLOCK_SIZE * BLOCK_SIZE:
        raise RuntimeError(
            f"Block {block_index}: expected 256 nonzero basis states (|amp|^2 > {PROB_THRESHOLD}), "
            f"got {len(nz_indices)}"
        )

    amps = np.abs(sv[nz_indices])
    max_dev = float(np.max(np.abs(amps - EXPECTED_AMPLITUDE)))
    if max_dev > AMP_TOLERANCE:
        raise RuntimeError(
            f"Block {block_index}: amplitude deviation {max_dev:.3e} exceeds tolerance {AMP_TOLERANCE}"
        )

    decoded = np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=np.uint8)
    seen_positions = set()
    for raw_idx in nz_indices:
        idx = int(raw_idx)
        pos = idx & 0xFF
        intensity = (idx >> 8) & 0xFF
        if idx != (pos + 256 * intensity):
            raise RuntimeError(f"Block {block_index}: unexpected basis index {idx}")
        if pos in seen_positions:
            raise RuntimeError(f"Block {block_index}: duplicate position {pos} in statevector")
        seen_positions.add(pos)
        decoded[pos // BLOCK_SIZE, pos % BLOCK_SIZE] = np.uint8(intensity)

    if len(seen_positions) != BLOCK_SIZE * BLOCK_SIZE:
        raise RuntimeError(
            f"Block {block_index}: decoded {len(seen_positions)} positions instead of 256"
        )

    wall_time = time.perf_counter() - build_start_time
    stats = QuantumBlockStats(
        block_index=block_index,
        qubits=int(qc.num_qubits),
        gate_counts=gate_counts,
        depth=depth_untranspiled,
        wall_time_sec=float(wall_time),
        nonzero_states=int(len(nz_indices)),
    )
    return decoded, stats


def embed_block_neqr(
    block: np.ndarray,
    sites: Sequence[int],
    target_bits: Sequence[int] | np.ndarray,
    block_index: int = 0,
) -> tuple[np.ndarray, QuantumBlockStats]:
    """Embed ciphertext bits into a 16x16 block via NEQR statevector simulation."""
    blk = _validate_block(block)
    if len(sites) != len(target_bits):
        raise ValueError(f"sites length {len(sites)} != target_bits length {len(target_bits)}")

    # Classical flip decision: flip intensity qubit 0 iff current LSB != target bit
    flip_sites: list[int] = []
    for s, bit in zip(sites, target_bits):
        off = int(s)
        cur_lsb = int(blk[off // BLOCK_SIZE, off % BLOCK_SIZE]) & 1
        if cur_lsb != (int(bit) & 1):
            flip_sites.append(off)

    t0 = time.perf_counter()
    qc, _, _ = build_neqr_block_circuit(blk, flip_sites=flip_sites)
    return simulate_and_decode_neqr(qc, block_index=block_index, build_start_time=t0)


def roundtrip_block_neqr(
    block: np.ndarray,
    block_index: int = 0,
) -> tuple[np.ndarray, QuantumBlockStats]:
    """Encode a 16x16 block into NEQR and statevector-decode it back to uint8 pixels."""
    blk = _validate_block(block)
    t0 = time.perf_counter()
    qc, _, _ = build_neqr_block_circuit(blk, flip_sites=None)
    return simulate_and_decode_neqr(qc, block_index=block_index, build_start_time=t0)

