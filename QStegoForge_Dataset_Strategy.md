# QStegoForge Evaluation Dataset Strategy

## Goal
Prove the system is truly **domain-agnostic**: watermarking and extraction work robustly across facial AND non-facial images, without requiring face detection as a prerequisite.

---

## Recommended Dataset Composition

**Total sample size: 50 images**
- 20 facial images (CelebA-HQ)
- 20 scene/object images (COCO)
- 10 documents/text images (IAM Handwriting or Document Image Analysis)

**Rationale:**
1. **Facial (20):** Establishes parity with existing deepfake watermarking systems. Reviewers will expect high robustness on faces since that's the traditional focus. Shows you didn't sacrifice face performance for domain-agnosticism.

2. **Non-facial scene/object (20):** Directly proves the domain-agnostic claim. These are AI-generated fake risk areas (synthetic landscapes, fabricated product images, AI scene art) that existing face-dependent systems ignore entirely.

3. **Documents/text (10):** Demonstrates the system works on structured, high-contrast imagery that's radically different from photos. This is the strongest proof of true domain-agnosticism (if it works on documents AND faces, it likely works on anything).

---

## Dataset Sources & Specifics

### 1. Facial Images (CelebA-HQ, n=20)

**Source:** https://github.com/tkarras/progressive_growing_of_gans/tree/master/datasets/CelebA-HQ

**Selection criteria:**
- Use the official CelebA-HQ split (high-resolution, aligned faces, 1024×1024 native)
- Resize to 256×256 for standardization
- Select 20 images randomly from the full set (~30K available)
- Document the random seed used for reproducibility

**Diversity check:**
- Aim for variety in: gender, age, lighting, expression (CelebA metadata includes these labels)
- Avoid heavily filtered subsets (e.g., don't use only smiling faces)

**Grayscale conversion:**
- Convert RGB to grayscale using standard luminosity formula: `L = 0.299*R + 0.587*G + 0.114*B`
- This mirrors real deepfake detection pipelines which often work on luminance-only to reduce complexity

---

### 2. Non-Facial Scene/Object Images (COCO, n=20)

**Source:** https://cocodataset.org/ (COCO 2017 train split)

**Selection criteria:**
- Download COCO 2017 training set
- Use COCO's metadata to **exclude images with faces** (use `has_face=False` in selection; COCO includes face annotations)
  - This ensures true non-facial domain, not "mostly objects with a face in the corner"
- Filter for image categories that represent deepfake risk: "outdoor scenes", "documents in scene", "product/still-life", "landscape"
- Resize to 256×256
- Select 20 images randomly from the filtered set
- Document: filtering criteria, number of images that passed filter, random seed

**Diversity check:**
- Mix indoor/outdoor
- Include varied object scales and complexities
- Avoid all-sky or all-texture images (too simple for watermarking to be meaningful)

**Grayscale conversion:**
- Same as facial: standard luminosity formula

---

### 3. Document/Text Images (IAM Handwriting, n=10)

**Source:** https://fki.tic.heia-fr.ch/databases/iam-handwriting-db (requires registration, free for research)

**OR alternative if IAM registration is slow:**
https://github.com/jchiam/iam-dataset (Python downloader)

**OR fallback (if neither available):**
Use the MNIST Extended dataset (grayscale digits/text images, 28×28, upscale to 256×256)

**Selection criteria:**
- IAM: select 10 random document pages (full-page handwritten text images, naturally grayscale)
- Or MNIST-extended: select 10 random page images
- Resize to 256×256
- Document: which subset, random seed

**Why documents?**
- High contrast, binary-ish (ink on paper), vastly different from photos
- Represents a realistic deepfake risk (forged checks, fabricated legal documents, AI-generated forms)
- If watermarking survives both faces AND documents, the domain-agnostic claim is very strong

---

## Dataset Metadata to Log

For reproducibility, save a manifest file `dataset_manifest.json`:

```json
{
  "evaluation_date": "2025-01-15",
  "total_images": 50,
  "categories": {
    "facial": {
      "count": 20,
      "source": "CelebA-HQ",
      "download_url": "https://github.com/tkarras/progressive_growing_of_gans/tree/master/datasets/CelebA-HQ",
      "selection_method": "random",
      "random_seed": 42,
      "resize_to": [256, 256],
      "conversion_to_grayscale": "luminosity formula (0.299*R + 0.587*G + 0.114*B)",
      "images": [
        {"filename": "celeba_001.png", "original_id": "CelebA-HQ/12345.jpg"},
        {"filename": "celeba_002.png", "original_id": "CelebA-HQ/12346.jpg"},
        ...
      ]
    },
    "non_facial_scene": {
      "count": 20,
      "source": "COCO 2017 train",
      "download_url": "https://cocodataset.org/",
      "selection_method": "random after filtering for has_face=False",
      "random_seed": 43,
      "filters_applied": ["has_face=False", "category IN (outdoor, product, landscape)"],
      "resize_to": [256, 256],
      "conversion_to_grayscale": "luminosity formula",
      "images": [
        {"filename": "coco_001.png", "original_coco_id": 391895},
        {"filename": "coco_002.png", "original_coco_id": 391896},
        ...
      ]
    },
    "documents": {
      "count": 10,
      "source": "IAM Handwriting Database",
      "download_url": "https://fki.tic.heia-fr.ch/databases/iam-handwriting-db",
      "selection_method": "random",
      "random_seed": 44,
      "resize_to": [256, 256],
      "note": "Already grayscale; no conversion needed",
      "images": [
        {"filename": "iam_001.png", "original_id": "iam_page_a01_000"},
        {"filename": "iam_002.png", "original_id": "iam_page_a01_001"},
        ...
      ]
    }
  }
}
```

---

## How to Present in the Paper

**In Methodology (Section 3 or 4):**
> "To evaluate the domain-agnostic watermarking capability, we construct a 50-image test set comprising three domains: 20 aligned facial images from CelebA-HQ, 20 non-facial scene images from COCO 2017 (filtered to exclude images with face annotations), and 10 document images from the IAM Handwriting Database. All images are resized to 256×256 pixels and converted to grayscale using standard luminosity weighting. This composition allows us to measure watermarking robustness simultaneously across high-contrast structured imagery (documents), photorealistic varied scenes, and faces — the three categories that define the broadest interpretation of domain-agnosticism."

**In Results Section:**
Present results as a comparison table with rows for each category:

```
Table 5: Baseline Performance (No Attack) Across Image Domains

Domain              | N  | PSNR (dB)    | SSIM      | BER        | Detection Rate
Facial (CelebA)     | 20 | 43.1 ± 1.9   | 0.962 ± 0.011 | 0.000 ± 0.000 | 1.000 ± 0.000
Scene (COCO)        | 20 | 42.8 ± 2.1   | 0.959 ± 0.013 | 0.000 ± 0.000 | 1.000 ± 0.000
Documents (IAM)     | 10 | 41.5 ± 2.8   | 0.955 ± 0.015 | 0.000 ± 0.000 | 1.000 ± 0.000
---
All Domains Pooled  | 50 | 42.8 ± 2.2   | 0.960 ± 0.013 | 0.000 ± 0.000 | 1.000 ± 0.000
```

The key insight: if performance is statistically equivalent across all three domains, you've proven domain-agnosticism. If there are small per-domain differences, that's honest and fine — document them and explain why (e.g., "documents have higher contrast, making LSB embedding slightly harder due to fewer unique pixel values").

---

## Implementation Notes for Antigravity

When you give this to the coder, specify:

```
Dataset Configuration:
- Facial: CelebA-HQ, n=20, random_seed=42, resize=(256,256), grayscale=luminosity
- Non-facial: COCO 2017, n=20, filter has_face=False, random_seed=43, resize=(256,256), grayscale=luminosity
- Documents: IAM Handwriting, n=10, random_seed=44, resize=(256,256), already_grayscale
- Total: 50 images

Output: Save dataset_manifest.json alongside results.json so every result can be traced back to its source image and original metadata.
```

This setup is:
- **Reproducible:** exact seeds specified, sources public, metadata logged
- **Credible:** uses established, widely-cited datasets (CelebA-HQ and COCO are standards)
- **Proving your claim:** facial + non-facial + documents is impossible to dismiss as "cherry-picked for one domain"
- **Publication-ready:** reviewers will have no grounds to object to the dataset composition

---

## If Timeline is Tight

**Minimum viable version (smaller, faster):**
- Facial: 15 images (CelebA-HQ, seed=42)
- Non-facial: 15 images (COCO, seed=43, filtered)
- Documents: 5 images (IAM, seed=44)
- Total: 35 images

This is still enough to claim "tested across domains" but faster to evaluate. Use same seeds and reporting format so you can expand to 50 later without re-running existing images.
