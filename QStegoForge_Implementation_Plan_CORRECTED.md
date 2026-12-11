# Implementation Plan — Closing QStegoForge Correctness Gaps (CORRECTED)

This is a revised implementation plan fixing critical technical issues identified in the initial draft. The changes ensure the implementation produces a system that genuinely matches the paper's claims.

---

## CRITICAL FIXES REQUIRED BEFORE CODING

### 1. Position-Conditioned MCX Embedding (Fix: Remove Classical Preprocessing)

**ISSUE:** The original plan mixed classical preprocessing (zeroing LSB bits before circuit creation) with quantum embedding. This violates the paper's claim of "quantum-circuit LSB operations."

**CORRECTION:**

- **Do NOT classically clear LSB planes.** The quantum circuit must embed both 0 and 1 payload bits quantumly.
- For each secret target position `p` (12-bit address, 0 ≤ p < 4096 for 64×64):
  - Compute the binary representation of `p`: `p_bits = [b11, b10, ..., b0]`
  - If payload bit at position `p` is **1**:
    - Apply MCX gate with **12 control qubits** (the position register, each controlled to match `p_bits`) and **1 target qubit** (`color_reg[LSB_plane]`)
    - Use the standard "open-control X-gate" wrapper: for any control qubit `q` that must be |0⟩ in `p_bits`, insert an X gate before the MCX to flip it to |1⟩ control logic, then X again after
  - If payload bit at position `p` is **0**:
    - Do not apply any gate (no-op) — or insert an identity gate for circuit structure consistency
  
  This ensures the quantum circuit unconditionally flips the LSB of pixel at position `p` if and only if the payload bit is 1, regardless of the original pixel value. This is true quantum embedding.

**Unit test required:**
```python
# Given: 64×64 grayscale cover image (arbitrary pixel values)
# Given: 8-bit payload and secret position list (from Kyber seed)
# Action: Build NEQR circuit, embed via MCX on positions matching payload
# Assertion: Decode circuit → recover watermarked image with exact LSBs flipped at secret positions
# Assertion: Run on statevector simulator (no shots, perfect state)
# Assertion: Assert pixel-by-pixel equivalence with classical LSB embedding at same positions
```

---

### 2. Frequency-Domain Embedding: Revised Approach

**ISSUE:** The original plan proposed conditioning MCX gates on "upper 7 qubits matching mid-frequency coefficient j" after QFT. This is infeasible — you cannot condition on unmeasured superposition states.

**CORRECTION — Choose One Path:**

#### **Path A: Skip True Quantum Frequency Embedding (Recommended for MVP)**

- Implement frequency-domain embedding classically as a separate mode:
  - Classical pipeline: Image → Classical QFT (via numpy/scipy) → select mid-frequency coefficients → embed payload via LSB → Classical IQFT → output
  - Mark this mode as `"classical_frequency"`
  - Compare against quantum spatial-LSB under the same attacks
  - This is honest and gives you a legitimate ablation: "classical frequency-domain is more robust than classical spatial LSB, as the literature predicts"

- Document in limitations: "Quantum frequency-domain embedding requires ancilla qubits or measurement-based feedback (Bayesian inference) not available in the current 20-qubit budget. Future work will explore these approaches."

#### **Path B: True Quantum Frequency Embedding (Advanced, if time permits)**

If you want to attempt true quantum frequency embedding:
- Increase qubit budget: add 3–4 ancilla qubits
- Use **amplitude encoding** or **phase-state manipulation** instead of trying to condition on frequency basis states:
  - Apply QFT to color_reg
  - Instead of conditioning on qubit values, apply a phase-rotation gate (R_z) parameterized by whether the current position is a target position (from classical data)
  - This embeds the payload in the phase, not in the amplitude
  - Apply IQFT to return to spatial domain
- This is more elegant but requires careful circuit design and verification
- Unit test: confirm phase-encoded bits survive the IQFT and can be extracted by measuring phase differences

**FOR THIS IMPLEMENTATION:** Use **Path A (classical frequency embedding)** for now. It's simpler, reproducible, and gives you a strong paper result (spatial-LSB vs frequency-domain ablation) without the qubit complexity. You can always extend to Path B later.

---

### 3. CRYSTALS-Kyber KEM with HKDF-Expand Key Derivation

**ISSUE:** Simple concatenation (`SHA3-256(secret || "payload")`) is not cryptographic domain separation.

**CORRECTION:**

Use HKDF-Expand (RFC 5869) for all key derivation:

```python
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand
from cryptography.hazmat.primitives import hashes

# Kyber512 KEM produces shared_secret (32 bytes)
# PRK (pseudorandom key) is the shared_secret itself
prk = shared_secret  # 32 bytes from Kyber512

# Derive watermark payload bits (8 bytes → 64 bits for 8-byte watermark)
hkdf_payload = HKDFExpand(
    algorithm=hashes.SHA3_256(),
    length=8,
    info=b"qstegoforge-watermark-payload-v1"
)
payload_bytes = hkdf_payload.derive(prk)
payload_bits = bin(int.from_bytes(payload_bytes, 'big'))[2:].zfill(64)

# Derive position-selection PRNG seed (32 bytes for full entropy)
hkdf_seed = HKDFExpand(
    algorithm=hashes.SHA3_256(),
    length=32,
    info=b"qstegoforge-position-seed-v1"
)
position_seed = hkdf_seed.derive(prk)
# Use position_seed to initialize ChaCha20 PRNG for position selection
```

**Unit tests required:**
```python
# Test 1: Correct Key
# Given: Kyber512 key pair (private_key, public_key)
# Given: original_image, payload
# Action: Encapsulate with public_key → ciphertext, shared_secret_A
#         Decapsulate with private_key → shared_secret_B
# Assertion: shared_secret_A == shared_secret_B
# Assertion: HKDF-derived payload_A == payload_B (same bits)
# Assertion: HKDF-derived seed_A == seed_B (same position sequence)

# Test 2: Incorrect Key
# Given: Two different Kyber512 key pairs (pair1, pair2)
# Given: Ciphertext C encapsulated with pair1.public_key
# Action: Decapsulate C with pair2.private_key → shared_secret_wrong
# Assertion: shared_secret_wrong != shared_secret_correct
# Assertion: HKDF-derived payload_wrong has chi-square test p-value < 0.01 (indistinguishable from random)
# Assertion: HKDF-derived seed_wrong produces position sequence indistinguishable from random
```

**kyber-py Validation:**
- Before using kyber-py in the pipeline, run it against official NIST Kyber512 test vectors:
  https://github.com/pqclean/PQClean/tree/main/crypto_kem/kyber512/ref
- If any test vector fails, reject kyber-py and either:
  a) Install system CMake and use liboqs-python
  b) Use an alternative pure-Python KEM with NIST test vector compliance (e.g., pycryptodome's Kyber if available)
- Document whichever library is used in requirements.txt with exact version

---

### 4. Resolution Scaling & Patch-Tiling

#### Patch Dimensions

- **Base patch size:** 64 × 64 pixels (requires 20 qubits per patch: 12 position + 8 color)
- **Supported image sizes:** Any H × W where both H and W are multiples of 64
  - 64×64: 1 patch
  - 128×128: 4 patches (2×2 grid)
  - 256×256: 16 patches (4×4 grid)
  - 512×512: 64 patches (8×8 grid)
- If image dimensions are not multiples of 64, pad to the nearest multiple using black (0-value) padding

#### Watermark Payload Distribution Across Patches

- Total payload capacity per patch: 8 bits (one byte)
- For an N-patch image: total watermark = N × 8 bits
- Distribute payload bits sequentially across patches: patch 0 gets bits [0:8], patch 1 gets bits [8:16], etc.
- If payload is shorter than patch count × 8 bits, repeat the payload cyclically across remaining patches (for redundancy)

#### Position Randomization Across Patches

- Derive a unique PRNG seed for each patch using HKDF-Expand with patch index:
  ```
  patch_seed[i] = HKDF-Expand(
      PRK=prk,
      info=b"qstegoforge-position-seed-v1-patch-" + str(i).encode(),
      length=32
  )
  ```
- Use patch_seed[i] to initialize the PRNG for position selection within that patch (addressing 0–4095)

#### Tamper Localization Across Patches

- At verification, check each patch independently
- A patch fails verification if more than a threshold number of bits are unrecoverable (e.g., > 2 out of 8 bits)
- Output a spatial heatmap marking which patches are authentic vs tampered
- Document that patch-boundary artifacts may appear in the heatmap (this is expected)

#### Logging Requirements

For each image processed:
- Log the patch grid size (e.g., "4×4 grid for 256×256 image")
- Log total qubits × patches (e.g., "20 qubits/patch × 16 patches = 320 total patch runs, 5120 qubits if run in parallel")
- Log total classical simulation time (e.g., "16 patches @ ~2.3 sec/patch = ~37 seconds total")

---

### 5. Explicit Mode Tracking

Every result must carry an `embedding_mode` and `extraction_mode` field:

```
embedding_mode ∈ {
  "quantum_spatial_statevector",
  "quantum_spatial_shots_2048",
  "quantum_spatial_shots_4096",
  "classical_spatial",
  "classical_frequency"
}
```

**NEVER** compute results that average or mix across modes. Each mode is a separate experiment.

Output format for `results.json`:

```json
{
  "experiment_id": "exp_001",
  "timestamp": "2025-01-15T10:23:45Z",
  "image_path": "datasets/celeba/image_001.png",
  "image_size": [256, 256],
  "patch_grid": [4, 4],
  "embedding_mode": "quantum_spatial_statevector",
  "extraction_mode": "quantum_spatial_statevector",
  "watermark_payload_bits": 64,
  "secret_key_hash": "sha3_256_of_kyber_private_key...",
  "baseline_metrics": {
    "psnr": 45.3,
    "ssim": 0.963,
    "bit_error_rate": 0.0,
    "detection_rate": 1.0
  },
  "attacks": [
    {
      "attack_type": "jpeg_compression",
      "attack_severity": 50,
      "post_attack_metrics": {
        "psnr": 28.1,
        "ssim": 0.801,
        "bit_error_rate": 0.125,
        "detection_rate": 0.875
      }
    },
    {
      "attack_type": "gaussian_noise",
      "attack_severity": 0.05,
      "post_attack_metrics": { ... }
    },
    {
      "attack_type": "rotation",
      "attack_severity": 15.0,
      "realigned": true,
      "post_attack_metrics": { ... }
    },
    {
      "attack_type": "rotation",
      "attack_severity": 15.0,
      "realigned": false,
      "post_attack_metrics": { ... }
    }
  ]
}
```

---

### 6. Dataset & Attack Suite Specification

**USER MUST CHOOSE:** Which dataset(s) to use?

- [ ] **Facial only:** CelebA-HQ (images aligned, high quality) — 50 images sampled randomly
- [ ] **Non-facial only:** COCO 2017 (scenes) — 50 images with "outdoor" or "indoor" categories, excluding images with faces (use COCO's metadata to filter)
- [ ] **Mixed:** 25 facial (CelebA-HQ) + 25 non-facial (COCO) — covers both domains
- [ ] **Documents:** IAM Handwriting Database (grayscale documents) — 50 samples

**IF NOT YET DECIDED:** Default to **Mixed (CelebA-HQ + COCO)** for broadest validation.

#### Attack Suite (Explicit Severities)

For each image and each (embedding_mode, dataset_category) combination, run:

| Attack Type | Severity Parameter | Values |
|---|---|---|
| JPEG Compression | Quality Factor | 90, 70, 50, 30 |
| Gaussian Noise | σ (std dev, normalized to [0,1]) | 0.01, 0.05, 0.1 |
| Rotation | Angle (degrees) | 5, 15, 45 |
| Rotation + Realignment | Angle + realign flag | 5/15/45 with realignment=True, then same angles with realignment=False |
| Composite (JPEG→Rotation→Noise) | (QF, angle, σ) | (50, 15, 0.05) — single representative composite |

**Attack implementation:**
- JPEG: Save image as JPEG at given QF, reload (simulates in-the-wild compression)
- Gaussian noise: Add N(0, σ²) to pixel values, clip to [0, 255]
- Rotation: Use affine rotation (scipy.ndimage.rotate or PIL.Image.rotate), then either realign via rescaling to original 256×256 or leave as-is
- Composite: Apply JPEG(50) → Rotate(15°, no realign) → GaussianNoise(0.05) in sequence

**For each (image, embedding_mode, attack_type, attack_severity) combination:**
- Compute: PSNR, SSIM, BER (bit error rate), detection rate (% of bits recovered correctly)
- Save to a single row in results.json (not averaged with other severities)

---

### 7. Statistical Reporting

All metrics reported as **mean ± std across 50 test images**, not per-image.

Example output table:

```
Embedding Mode: quantum_spatial_statevector
Dataset: CelebA-HQ + COCO (mixed)
N = 50 images

Baseline (No Attack):
  PSNR:     43.2 ± 1.8 dB
  SSIM:     0.961 ± 0.012
  BER:      0.0 ± 0.0
  DR:       1.0 ± 0.0

JPEG Compression (QF=50):
  PSNR:     28.3 ± 2.1 dB
  SSIM:     0.805 ± 0.031
  BER:      0.156 ± 0.048
  DR:       0.844 ± 0.048

Rotation (15°, realigned):
  PSNR:     42.8 ± 1.9 dB    [unchanged because realignment preserves pixel values]
  SSIM:     0.958 ± 0.013
  BER:      0.031 ± 0.025    [slight error due to interpolation during realignment]
  DR:       0.969 ± 0.025

Rotation (15°, NOT realigned):
  PSNR:     N/A (spatial mismatch)
  SSIM:     N/A
  BER:      0.5 ± 0.0        [random, no synchronization]
  DR:       0.5 ± 0.0        [chance]

...
```

---

## Implementation Checklist

- [ ] Fix NEQR bitstring parsing (MSB/LSB slice order)
- [ ] Implement position-conditioned MCX embedding (no classical preprocessing)
- [ ] Choose frequency-domain path (A: classical, or B: quantum with ancilla)
- [ ] Implement HKDF-Expand key derivation for Kyber KEM
- [ ] Run kyber-py against NIST test vectors, document result
- [ ] Implement patch-tiling for H×W images as multiples of 64×64
- [ ] Implement per-patch HKDF seed derivation
- [ ] Add explicit embedding_mode/extraction_mode tracking to all results
- [ ] Specify dataset choice (user input required)
- [ ] Implement full attack suite with explicit severities
- [ ] Generate results.json with per-image, per-attack data
- [ ] Compute and report mean ± std across 50-image dataset
- [ ] Create LIMITATIONS.md documenting: 64×64 patch size, 20-qubit budget, classical simulation only, etc.
- [ ] Create RESULTS.md mapping each paper claim to a specific result in results.json

---

## Verification Plan

```bash
# 1. Run unit tests
python -m pytest tests/test_embedder.py -v
python -m pytest tests/test_kyber.py -v
python -m pytest tests/test_patch_tiling.py -v

# 2. Run full evaluation
python evaluate.py --dataset celeba_coco --modes quantum_spatial_statevector classical_spatial classical_frequency --n_images 50

# 3. Inspect output
cat results/results.json | jq '.[0]'  # first image result
python plot_results.py  # generate comparison tables and plots
```

---

## Important Notes for the Coder

1. **Do not optimize toward threshold values.** The MIN_DETECTION, MIN_PSNR, MIN_SSIM values in config.py are evaluation floors, not tuning targets. If actual measurement is lower, report it honestly.

2. **Do not mix embedding modes in results.** Each mode is a separate system. Report them separately. Ablation comparisons are valuable, but they must be transparent.

3. **The paper's claims must be updated to match measured results, not the other way around.** After running evaluate.py, the abstract's numbers will be determined by results.json, not pre-written expectations.

4. **Realistic robustness expectations:** LSB watermarks (quantum or classical) will degrade significantly under diffusion removal attacks. A detection rate of ~50% (chance) under heavy compression or diffusion attacks is expected and honest. This is why the ablation (spatial vs frequency) is valuable — frequency-domain should beat spatial.
