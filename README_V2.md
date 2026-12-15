# QStegoForge v2

Reproducible evaluation and post-quantum fragile image authentication suite (`qsf2`), frozen at Phase 8.

## 1. Environment Setup

- Python 3.11 (`3.11.9` used during development)
- Pinned dependencies are in [`requirements_v2.txt`](requirements_v2.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_v2.txt
.\.venv\Scripts\python.exe verify_locked.py
.\.venv\Scripts\python.exe -m pytest tests_v2/ -v
```

Note for Windows sandboxed runs of legacy `tests/`: Qiskit's `stevedore` / transpiler cache may require setting `LOCALAPPDATA` to a writable directory; all `qsf2` classical benchmarks keep `qiskit` unimported.

## 2. Repository Structure by Phase

- **Locked baseline (`results/`, `results_locked_backup/`, `verify_locked.py`, `io_utils.py`)**: SHA-256 locked v1 results (`MANIFEST.json`, 490 hashes) and append-only `results_v2/` JSON writer with code fingerprinting.
- **Phase 0 (`phase0_scripts/`)**: Environment capture, dataset SHA-256 manifest (`50` 256×256 grayscale images), and v1 pipeline variability baseline.
- **Phase 1 & 1.1 (`qsf2/crypto.py`, `phase1/`, `phase1_1/`)**: ML-KEM-512 (`kyber-py`), ML-DSA-44 (`dilithium-py`), SHA3-256, SHAKE-256 keystream/permutation, and NIST ACVP KAT vectors.
- **Phase 2 & 2.1 (`qsf2/scheme.py`, `qsf2/quantum.py`, `phase2/`, `phase2_1/`)**: Initial classical/NEQR embed-verify core and Phase 2.1 sub-digest localization fix.
- **Phase 2B (`phase2b/`)**: Post-quantum credential capacity budget and PSNR/SSIM modeling.
- **Phase 3a & 3a.1 (`qsf2/attacks.py`, `qsf2/metrics.py`, `phase3a/`, `phase3a_1/`)**: 50-image, 7,000-case localized tamper benchmark, dual ground truth (`GT_content` / `GT_pixel`), and resolution-bound analysis.
- **Phase 3b (`phase3b/`)**: Stable Diffusion v1.5 inpainting tooling and 40 validated diffusion edits (`20` images × `{64, 128}`).
- **Phase 4a, 4b, 4c (`qsf2/hybrid.py`, `qsf2/hybrid_a2.py`, `phase4a/`, `phase4b/`, `phase4c/`)**: Site-masked canonicalization `M(I, S)`, public Variant A, KEM-keyed Variant B, and own-block digest Variant A2.
- **Phase 5a (`qsf2/baselines.py`, `phase5a/`)**: Pluggable signers (`ML-DSA-44/65/87`, `Ed25519`), symmetric HMAC baselines (`W1`, `W2`, `W3`), and transplant/collage/key-compromise attacks.
- **Phase 5b (`qsf2/sweep.py`, `phase5b/`)**: Resolution and digest-length sweep across `s ∈ {8, 16, 32}` and `d ∈ {8, 16, 24, 32}`.
- **Phase 5c (`qsf2/a3.py`, `phase5c/`)**: Scheme A3 (global digest `D` signed + credential pad-bit zero check) and adaptive collision forgery demonstration against A2.
- **Phase 6b (`phase6b/`)**: Lossless re-encoding vs. metadata-chunk stripping and lossy control study (`L1`–`L12`, `D1`–`D7`), plus PNG file-size overhead.
- **Phase 7 (`qsf2/a3_quantum.py`, `phase7/`)**: Block-wise 16-qubit NEQR statevector equivalence and transpiled gate/depth resource analysis for A3 (`s=16`, `d ∈ {8, 32}`).
- **Phase 8 (`phase8/`, `README_V2.md`)**: Final A3 `(16, 32)` benchmark freeze, audited `report_numbers` extractor, deviations register, and reproduction scripts.

## 3. Results Folders (`results_v2/`)

- `results_v2/phase0/` .. `results_v2/phase7/`: Immutable per-phase JSON measurements, manifests, and `phase_summary.json` records.
- `results_v2/benchmark/`: Sample PNGs and validated diffusion raw/mask pairs.
- `results_v2/final/`: Frozen Phase 8 outputs:
  - `a3_16_32_benchmark.json`: Complete A3 `(16, 32)` benchmark, controls, diffusion, and paired comparisons.
  - `report_numbers.json` & `report_numbers.txt`: Programmatically extracted provenance-linked metrics.
  - `deviations_register.json`: Aggregated `tests_removed_or_relaxed`, `deviations`, acceptance status, and `narrative_not_measured`.
  - `phase_summary.json`: Final freeze summary and file hashes.

## 4. Governance Rules

1. **Locked v1 results**: `verify_locked.py` verifies `results/` against `results_locked_backup/MANIFEST.json` before every phase script.
2. **Append-only `results_v2/`**: All JSON outputs go through `io_utils.write_json`, recording UTC timestamp, Python/library versions, seed, mode, and `code_fingerprint()`.
3. **No parameter tuning or test weakening**: All seeds are fixed and recorded; empty-ground-truth cases and negative findings are reported rather than dropped.
4. **No silent fallbacks**: NEQR decoding validates exact statevector counts/amplitudes; image inputs must be exact `256×256` `uint8` grayscale.

## 5. Scheme A3 Overview (`s=16, d=32`)

- **Image & Grid**: `256×256` `uint8` grayscale partitioned into `256` row-major `16×16` blocks (`b = by * 16 + bx`).
- **Public Site Layout**: For each block `b`, `108` pixel offsets are drawn from `keyed_permutation(SHA3-256(b"QSF2-public-layout-v1"), b"A" + b.to_bytes(2, "big"), 256)`.
- **Site-Masked Canonicalization `M(I, S)`**: Bit-plane 0 is cleared only at the union `S` of all `256 × 108 = 27,648` site pixels; all non-site pixels retain their LSBs.
- **Per-Block Layout**:
  - Sites `0..31`: the `32`-bit truncated `SHA3-256` sub-digest of `M`-block `b`.
  - Sites `32..107` (`76` bits/block, `19,456` bits total): credential stream `framing (48 bits) || ML-DSA-44 signature (2,420 bytes = 19,360 bits) || zero pad (48 bits)`.
- **Signed Message**:
  `b"QSF2-A3-v1-s16-d32" || H (2B BE) || W (2B BE) || SHA3-256(table_bytes) || D`,
  where `table_bytes` is the concatenation of all `256` 4-byte block sub-digests read from the image, and `D` is `SHA3-256(b"QSF2-global" + M.tobytes())` recomputed from the received image.
- **Verification Outputs**: `verify_A3(img, 16, 32, pk)` requires only `pk` and returns `sig_valid`, `framing_ok`, `pad_ok`, `flagged_blocks`, `n_flagged`, `tamper_map`, `tamper_score`, and `authentic_strict = sig_valid and framing_ok and pad_ok and (n_flagged == 0)`.

## 6. Explicit Limitations

- **Fragile to lossy processing**: A3 is not robust to JPEG compression, lossy WebP, Gaussian noise, or resizing; any pixel change invalidates verification.
- **Exact lossless pixels only**: Tamper evidence and clean verification hold only when pixels are preserved bit-for-bit (e.g., lossless PNG/TIFF/BMP/WebP).
- **Block-level localization**: Spatial localization granularity is the `s × s` block size (`16×16` at default).
- **Credential-only LSB edits**: Modifying only credential or pad LSB sites is detected (`authentic_strict == False` via `sig_valid` or `pad_ok`), but not spatially localized to a block (`n_flagged == 0`).
- **Non-constant-time PQC**: Pure-Python `kyber-py` and `dilithium-py` implementations are not constant-time; no side-channel resistance is claimed.
- **No quantum advantage or hardware execution**: `qsf2/a3_quantum.py` is a classical-decision NEQR statevector equivalence and resource study on `AerSimulator(method="statevector")`.
- **Not a deepfake detector**: A3 authenticates pixel integrity relative to an issuer-signed image; it makes no claim about semantic realism or synthetic origin prior to signing.
- **Symmetric MAC comparison**: A keyed symmetric HMAC baseline (`W3`) achieves equivalent tamper detection at lower bit/computation overhead; A3's contribution is public verifiability without a shared verification secret and post-quantum unforgeability.
- **Security assumptions**: A3 relies on ML-DSA-44 unforgeability and SHA3-256 collision resistance; no formal security proof is included.

