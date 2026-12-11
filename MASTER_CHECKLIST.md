# QStegoForge Publication Workflow — Master Checklist

## Overview

You have 5 documents + 1 Python script to take you from current draft → publishable paper in ~8 weeks.

---

## Files You Have

| File | Purpose | Use When |
|------|---------|----------|
| `QStegoForge_Antigravity_Prompt.md` | High-level requirements | Give to Antigravity (coder) |
| `QStegoForge_Implementation_Plan_CORRECTED.md` | Detailed technical specs | Give to Antigravity (coder) |
| `QStegoForge_Dataset_Strategy.md` | Evaluation dataset composition | Reference + give to Antigravity |
| `DATASET_PREPARATION_GUIDE.md` | Download/prep 50 images | You execute this step |
| `prepare_datasets.py` | Automate image processing | You run this script |

---

## Timeline & Phases

### PHASE 1: Prepare Datasets (YOU, 2–3 hours)

**Goal:** Generate a `datasets/` folder with 50 prepared images

- [ ] Read `DATASET_PREPARATION_GUIDE.md` (15 min)
- [ ] Download CelebA-HQ or CelebA (30–60 min, mostly waiting)
- [ ] Download COCO 2017 train (30–60 min, mostly waiting)
- [ ] Download IAM Handwriting OR fallback dataset (10–20 min)
- [ ] Install Python dependencies: `pip install opencv-python pillow numpy`
- [ ] Run `prepare_datasets.py` (5–15 min)
- [ ] Verify output: 20+20+10 = 50 PNG images + `dataset_manifest.json`

**Deliverable:** `datasets/` folder ready to hand off

---

### PHASE 2: Build Implementation (ANTIGRAVITY, 4–6 weeks)

**Goal:** Implement QStegoForge corrections and run full evaluation

**What you give Antigravity:**
- `QStegoForge_Antigravity_Prompt.md` (high-level)
- `QStegoForge_Implementation_Plan_CORRECTED.md` (detailed)
- `QStegoForge_Dataset_Strategy.md` (evaluation methodology)
- `datasets/` folder (prepared images)

**What Antigravity does:**
1. Implement all fixes from the corrected plan:
   - Fix NEQR bitstring parsing ✓
   - Implement position-conditioned MCX embedding ✓
   - Choose frequency-domain path (recommend: classical) ✓
   - Integrate CRYSTALS-Kyber + HKDF-Expand ✓
   - Add patch-tiling for 256×256 images ✓
   - Track all embedding modes explicitly ✓
2. Run full evaluation:
   - All 50 images ✓
   - All 5 embedding modes ✓
   - All attack types + severities ✓
   - Generate `results.json` with mean±std ✓
3. Produce `LIMITATIONS.md` and `RESULTS.md` ✓

**Deliverable:** `results.json` + code + documentation

---

### PHASE 3: Write Paper (YOU, 2–4 weeks)

**Goal:** Rewrite paper's Abstract, Methods, and Results to match measured data

**What you do:**
1. Receive `results.json` from Antigravity
2. Work with me to rewrite:
   - Abstract (update numbers to match measured results)
   - Methodology section (clarify what was implemented)
   - Results & Discussion (present findings honestly)
3. Create publication-ready PDF

**Key principle:** Numbers come from `results.json`, not expectations

---

## Detailed Checklist

### BEFORE YOU START DOWNLOADING

- [ ] You understand the dataset composition: 20 facial + 20 scene + 10 document
- [ ] You have ~50–100 GB free disk space (for downloading; compressed after prep)
- [ ] You have decent internet (~2–4 hours for all downloads)
- [ ] You have Python 3.8+ installed

### DOWNLOAD & PREPARE DATASETS

- [ ] Download CelebA-HQ (~3 GB) or CelebA (~1.3 GB) → extract to `celeba_raw/`
- [ ] Download COCO train2017 (~13 GB) → extract to `coco_raw/`
- [ ] Download IAM Handwriting (~600 MB) → extract to `iam_raw/`
  - OR use MNIST-Extended as fallback
- [ ] Install Python deps: `pip install opencv-python pillow numpy`
- [ ] Run script: 
  ```bash
  python prepare_datasets.py \
      --output_dir ./datasets \
      --celeba_src ./celeba_raw \
      --coco_src ./coco_raw \
      --iam_src ./iam_raw
  ```
- [ ] Verify output:
  ```bash
  ls datasets/celeba/ | wc -l   # Should be 20
  ls datasets/coco/ | wc -l     # Should be 20
  ls datasets/documents/ | wc -l # Should be 10
  cat datasets/dataset_manifest.json | head -20
  ```

### PACKAGE FOR ANTIGRAVITY

- [ ] Create a folder: `QStegoForge_Complete/`
- [ ] Copy into it:
  ```
  QStegoForge_Complete/
  ├── datasets/                                    [your prepared images]
  ├── QStegoForge_Antigravity_Prompt.md
  ├── QStegoForge_Implementation_Plan_CORRECTED.md
  ├── QStegoForge_Dataset_Strategy.md
  └── README.txt  [optional, with instructions]
  ```
- [ ] Create simple `README.txt` for Antigravity:
  ```
  QStegoForge Implementation Package
  
  You will implement this project according to three documents:
  1. QStegoForge_Antigravity_Prompt.md — overview
  2. QStegoForge_Implementation_Plan_CORRECTED.md — technical details
  3. QStegoForge_Dataset_Strategy.md — evaluation methodology
  
  Pre-prepared datasets are in: datasets/
  
  Your deliverables:
  - Corrected, working code
  - results.json (all measurements)
  - LIMITATIONS.md (honest statement of scope)
  - RESULTS.md (mapping results to paper claims)
  
  Do NOT optimize toward targets. Report what you measure.
  ```
- [ ] Upload to Antigravity

### WHEN ANTIGRAVITY RETURNS RESULTS

- [ ] You receive `results.json`
- [ ] Review results.json structure and spot-check numbers
- [ ] Run basic sanity checks:
  - PSNR for unattacked images > 30 dB? ✓
  - SSIM for unattacked images > 0.9? ✓
  - Detection rate for unattacked baseline = 1.0? ✓
  - Across domains (facial/scene/document), metrics similar? ✓
- [ ] Extract key numbers from results.json:
  ```
  Baseline (unattacked):
    - PSNR: ?
    - SSIM: ?
    - Detection rate: ?
  
  Best-case robustness (which attack survives best?):
    - Attack type: ?
    - Detection rate: ?
  
  Worst-case robustness (which attack worst?):
    - Attack type: ?
    - Detection rate: ?
  ```

### REWRITE PAPER

- [ ] Update Abstract with measured numbers (not expectations)
  - Replace "PSNR above 42 dB" with measured mean±std
  - Replace "detection rates exceeding 96%" with measured rates
  - Be honest about which conditions those apply to (baseline? under attack?)
- [ ] Update Methodology:
  - Clarify embedding mode used (quantum vs classical)
  - Explain patch-tiling approach
  - State dataset composition (20/20/10 across 3 domains)
- [ ] Write Results section:
  - Table 1: Baseline performance (no attack) across domains
  - Table 2: Performance under different attack types/severities
  - Table 3: Mode comparison (quantum vs classical)
  - All numbers from results.json
- [ ] Write Discussion:
  - Explain where robustness is high vs low
  - Explain why (LSB fragility under lossy attacks, expected from literature)
  - Discuss frequency-domain approach as ablation/future work
- [ ] Create LIMITATIONS section:
  - 64×64 patch size constraint
  - 20-qubit budget for quantum circuits (classical simulation only)
  - Evaluated on 50 images (small dataset, N<75)
  - LSB-based embedding inherently fragile to diffusion removal
- [ ] Final review:
  - No claim in paper contradicts LIMITATIONS.md ✓
  - Every number in paper exists in results.json ✓
  - Honest about trade-offs and limitations ✓

### SUBMIT PAPER

- [ ] Target venue selected (conference/journal)
- [ ] Paper formatted per venue guidelines
- [ ] All figures/tables point to results.json rows
- [ ] Reproducibility statement: "Code and dataset_manifest available at [repo]"
- [ ] Submit!

---

## Key Principles (Don't Forget!)

1. **Numbers come from results.json, not targets**
   - If measured PSNR is 41 dB (below the 42 dB target), report 41 dB
   - Do NOT adjust the metric to make it match the target

2. **Be honest about robustness**
   - LSB watermarks degrade under JPEG/noise/diffusion — that's expected
   - Report what you measure; don't hide negative results
   - Use ablations to show where robustness is better (frequency vs spatial)

3. **Domain-agnostic claim is proven by the dataset composition**
   - 20 facial + 20 scene + 10 document = credible proof
   - Show metrics per domain (don't average across them)

4. **Quantum vs classical distinction must be clear**
   - If results come from classical LSB, label them as classical
   - If from quantum circuit simulation, label as quantum
   - Don't mix modes in a single reported number

5. **Reproducibility is critical**
   - dataset_manifest.json with fixed seeds (42, 43, 44)
   - results.json with every image, mode, attack combination
   - RESULTS.md mapping each paper claim to a specific result row

---

## Expected Outcomes

After Phase 3, you should have:

✅ A working QStegoForge implementation (Phase 2)  
✅ Honest measurement of performance across 3 domains (Phase 2)  
✅ A paper with claims backed by measured data (Phase 3)  
✅ Clear LIMITATIONS section explaining scope (Phase 3)  
✅ Publishable version targeting WACV/AAAI/IJCAI conference (Phase 3)

---

## Estimated Timeline

| Phase | Duration | Owner |
|-------|----------|-------|
| Phase 1: Dataset prep | 2–3 hours | You |
| Phase 2: Implementation | 4–6 weeks | Antigravity |
| Phase 3: Paper writing | 2–4 weeks | You + me |
| **Total** | **~8–11 weeks** | — |

---

## Contact Antigravity

When you're ready (after Phase 1), contact Antigravity with:

```
Subject: Build QStegoForge implementation from attached specification

I need you to implement QStegoForge according to three documents:
1. QStegoForge_Antigravity_Prompt.md — overview and requirements
2. QStegoForge_Implementation_Plan_CORRECTED.md — detailed technical specification
3. QStegoForge_Dataset_Strategy.md — evaluation methodology

Pre-prepared datasets are provided in: datasets/

Your deliverables:
- Working Python code implementing all corrections from the plan
- results.json with complete evaluation metrics (all 50 images, all modes, all attacks)
- LIMITATIONS.md documenting scope and constraints
- RESULTS.md mapping paper claims to results.json

Key principle: Do NOT optimize toward target thresholds. Report what you measure.
Timeline: 4–6 weeks

Attached: [QStegoForge_Complete.tar.gz or Zip]
```

---

## Questions Before You Start?

- Comfortable with the dataset prep? Any issues downloading?
- Want to do 50 or expand to 75 images now?
- Have feedback on the implementation plan before Antigravity starts?
- Anything else unclear?

Otherwise: **You're ready to start Phase 1!**
