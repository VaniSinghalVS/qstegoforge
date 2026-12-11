# QStegoForge — Implementation Specification for Antigravity

## Context

You are extending an existing project called QStegoForge: a quantum-safe steganographic
watermarking system for deepfake detection. It combines NEQR (Novel Enhanced Quantum
Representation) for quantum image encoding, CRYSTALS-Kyber for post-quantum key
encapsulation, and SHA-3 for hashing. The current implementation has several
correctness gaps between what it actually does and what the accompanying research
paper claims. Your job is to close those gaps — not by changing the paper's
numbers, but by making the code do what the paper says, and by making the
evaluation honest enough that the paper can simply report what the code measures.

**Hard rule: never write code or reports that work backward from a target number.**
`MIN_DETECTION`, `MIN_PSNR`, `MIN_SSIM` in config.py are floors to evaluate against,
not values to tune the pipeline toward. If a real measurement falls short of a
threshold, log it as a failure/limitation — do not adjust the metric calculation,
the test images, or the attack parameters to make it pass. All reported numbers
must come from an evaluation script that anyone can re-run and reproduce.

---

## 1. Fix the quantum embedding so it is actually position-conditioned

**Current bug:** X gates are applied to the NEQR color register's LSB qubit
unconditionally, flipping the LSB of *every* pixel simultaneously. The real
spatial selectivity (embedding only at Kyber-seeded secret positions) is done
classically outside the circuit. This contradicts the paper's claim of
"quantum-circuit LSB operations... with target pixel positions selected through
a Kyber-seeded pseudo-random permutation."

**Required fix:** Implement true position-conditioned embedding using
multi-controlled NOT (MCX) gates:

- For each secret target position `p` (a 12-bit address for a 64×64 image),
  construct an MCX gate where the **control qubits are the 12 position
  register qubits set to match the binary address of `p`** (using X gates to
  flip controls that should be 0, per standard "open control" technique) and
  the **target qubit is the color register's LSB qubit** (or qubits 0..k-1 for
  LSB_DEPTH > 1).
- This means the X-flip on the color LSB only fires when the position register
  is in the computational basis state corresponding to `p`. This is the actual
  quantum-circuit analogue of "flip the LSB of pixel p only."
- Verify correctness with a unit test: build the circuit for a known 4×4 toy
  image, embed a known bit pattern at known positions, simulate, decode via
  inverse NEQR, and assert the recovered pixel values match expected output
  exactly (no shot-based sampling — use statevector simulation for this
  correctness test, not shot-based measurement).
- Report circuit depth and gate count for 64×64 (20 qubits) so the paper can
  honestly state circuit complexity.

## 2. Make "quantum mode" vs "classical fast mode" explicit everywhere

**Current bug:** "Fast mode" (classical LSB) is treated as behaviorally
equivalent to quantum-circuit embedding, and it's unclear which mode produced
the headline metrics.

**Required fix:**
- Every result (CSV row, JSON record, figure, log line) must carry an explicit
  `embedding_mode` field: `"quantum_statevector"`, `"quantum_shots_N"` (where N
  is shot count), or `"classical_lsb"`.
- Never merge or average metrics across modes in a single reported number.
- Produce a comparison table across modes (statevector vs shots=2048 vs
  shots=4096 vs classical) showing PSNR/SSIM/detection-rate degradation as a
  function of shot count, since this is itself a publishable finding (it
  quantifies the quantum-simulation cost of using NEQR practically).

## 3. Add a frequency-domain embedding mode (the actual robustness contribution)

**Why:** Spatial LSB embedding — quantum or classical — is fragile to JPEG,
Gaussian noise, and especially diffusion-based removal attacks. This is
well-established in the literature you already cite (Zhang et al.'s ZoDiac
moved to frequency/latent-space embedding for exactly this reason). Claiming
LSB survives diffusion attacks at >96% will not be believed and will likely
not be true. Build a second embedding mode that gives you a legitimate
robustness story:

- Implement a Quantum Fourier Transform (QFT) stage applied to the NEQR color
  register (or to blocks of it, mirroring block-DCT) to move into a
  frequency-domain representation.
- Embed the watermark payload in **mid-frequency coefficients** (not DC, not
  highest-frequency — same rationale as classical DCT watermarking: DC carries
  too much perceptual weight, high frequencies are destroyed by compression).
- Use the Kyber-derived seed to select which coefficients carry the payload,
  same as the spatial mode.
- Apply inverse QFT to return to the NEQR pixel representation before
  classical readout/storage.
- Build this as `embedding_mode = "quantum_frequency"` and run it through the
  *same* attack suite as the spatial modes, so the paper can present a direct,
  honest ablation: spatial-LSB robustness vs frequency-domain robustness,
  quantum vs classical, under identical attacks.

## 4. Resolution scaling via patch tiling

**Current bug:** Hard 64×64 constraint with no path to realistic image sizes,
while the paper implies general applicability.

**Required fix:**
- Implement patch-based processing: tile larger images (e.g. 256×256, 512×512)
  into 64×64 (or configurable) blocks, run NEQR encode/embed/decode per patch,
  reassemble.
- Document the qubit cost per patch and total simulation cost for N patches
  (this is classical-simulation cost, not actual quantum hardware cost — be
  explicit about that distinction in logs and docs).
- Report whether/how watermark detection and tamper localization behave at
  patch boundaries (this is a real limitation worth stating plainly rather
  than hiding).

## 5. Real CRYSTALS-Kyber integration

- Use a real, maintained Kyber implementation (e.g. `liboqs-python` bindings to
  liboqs, which has NIST-standardized ML-KEM/Kyber512/768/1024). Do not hand-roll
  lattice cryptography.
- Confirm and document the exact flow: Kyber512 KEM → 32-byte shared secret →
  SHA3-256(shared_secret) → derive (a) the watermark payload bits and (b) the
  seed for the position-selection PRNG, via clearly separated domain-separated
  hashing (e.g. `SHA3-256(secret || "payload")` vs `SHA3-256(secret || "seed")`)
  so the two derived values are not trivially related.
- If the payload needs to be longer than one hash output, use a documented KDF
  (HKDF-Expand with SHA3) rather than ad hoc concatenation.
- Unit test: confirm that decapsulation with the correct private key reproduces
  the identical payload and position sequence, and that an incorrect/mismatched
  private key produces a payload and position sequence indistinguishable from
  random (include a basic statistical test, e.g. chi-square on bit distribution,
  not just "looks different").

## 6. Attack suite and statistical evaluation requirements

- Evaluate on a real, named dataset sample (not single images) — minimum 50–100
  test images per condition, drawn from a dataset you can name in the paper
  (e.g. a public face dataset for facial, a public scene/document dataset for
  non-facial).
- For each (embedding_mode, attack_type, attack_severity) combination, report
  mean ± standard deviation across the test set, not a single run.
- Attack suite must include, at minimum, multiple severities each: JPEG
  compression (e.g. quality 90/70/50/30), Gaussian noise (multiple σ), rotation
  (multiple angles, with and without realignment — report both, since your own
  assumptions doc notes 0% detection without realignment, and that's an
  important, honest result to show, not hide), and at least one real
  diffusion-based removal attack (e.g. running attacked images through a
  publicly available diffusion-based watermark-removal or regeneration
  pipeline, not a synthetic stand-in).
- Output a single machine-readable results file (CSV or JSON) that is the
  literal source of every number that ends up in the paper's results tables —
  no manual transcription/rounding that isn't reproducible from this file.

## 7. Reproducibility and documentation

- requirements.txt / environment.yml pinning exact versions (Qiskit, liboqs-python,
  numpy, scikit-image for SSIM, etc.).
- Fixed random seeds for all stochastic components, with seeds logged per run.
- A `LIMITATIONS.md` that states plainly, in the same terms as your assumptions
  document: the 64×64-per-patch simulation constraint, the shot-count vs
  reconstruction-fidelity tradeoff, the fact that quantum operations are
  classically simulated (not run on physical quantum hardware), and the
  expected fragility of spatial-LSB mode under destructive attacks. This file
  should be written so that nothing in the paper's claims can contradict it —
  treat it as the single source of truth both you and the paper draft must
  agree with.
- A `RESULTS.md` or notebook that maps every number in the paper directly to a
  row/cell in the results file from (6), with the exact command used to
  generate it.

## 8. Deliverables checklist (confirm each explicitly when done)

- [ ] Position-conditioned MCX-gate embedding, with passing correctness unit test
- [ ] embedding_mode field on every result, no cross-mode averaging
- [ ] Working quantum_frequency (QFT-domain) embedding mode, benchmarked against quantum/classical spatial-LSB
- [ ] Patch-tiling support for ≥256×256 images with documented qubit/runtime cost
- [ ] Real liboqs-based Kyber512 integration with domain-separated key derivation, unit-tested for correct/incorrect key behavior
- [ ] Full attack suite run on ≥50 images per condition, mean±std reported, raw results file produced
- [ ] LIMITATIONS.md and RESULTS.md consistent with actual measured numbers (not target thresholds)
- [ ] Explicit statement of which results are statevector-simulated, shot-simulated, or classical-equivalent, with no mode silently substituted for another
