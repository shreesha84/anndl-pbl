# Deepfake Image Detection: Empirical Study & Implementation Plan (Agent-Ready Spec)

**Course Project:** Artificial Neural Networks and Deep Learning  
**Environment:** Google Colab GPU (L4 / A100, Google AI Pro)  
**Positioning (Publishable Track A Upgrade):** Rigorous empirical benchmark **paired with a targeted, publishable methodological contribution**. First, we systematically audit forensic shortcuts, cross-generator generalization, and distortion robustness across spatial CNNs, a position-preserving 2D DCT dual-branch CNN (building on dual-branch literature such as F3-Net), and a frozen CLIP ViT-L/14 linear probe (following Ojha et al., *UnivFD*, CVPR 2023). Second, motivated directly by our empirical findings (metadata/grayscale confounders in E0, distortion collapse in E4, and unseen-generator gaps in E3/E6), we introduce **E9: Spectrum-Gated Frozen CLIP + YCbCr 2D DCT Hybrid with Forensic Debiasing** — a lightweight (~1.2M trainable parameters) adaptive fusion architecture evaluated strictly against all E1–E7 baselines without redoing Steps 1–5.

---

## 1. Execution Tracks (Choose Before Starting)

| Parameter | Track A: Full Plan (Recommended if 3–10 days) | Track B: 1-Day Accelerated Sprint (10–14 hrs) |
| :--- | :--- | :--- |
| **Dataset Size** | Full DFF (~120,000 images; 30k per class) | Stratified DFF subsample (40,000 images; 10k per class, split by `source_id`) |
| **Target GPU** | Colab L4 (~1.7–1.9 units/hr) or A100 | Colab A100 (~5.3–8.9 units/hr), `bfloat16`, batch size 128–256 |
| **Seeds** | 3 seeds (`42, 43, 44`) for E1 EffNet, E2, E3; 1 seed for ResNet-50, E5, E7 | 1 seed (`42`) for all runs + 1,000-sample bootstrap 95% CIs on test AUC |
| **Total CNN Runs** | ~22–26 runs + 1 cached CLIP probe | 10 runs + 1 cached CLIP probe |
| **Active GPU Time** | ~18–25 hrs (L4) / ~8–12 hrs (A100) | ~3–5 hrs (A100) |

---

## 2. Datasets & Forensic Rules

### 2.1 Primary Dataset: DeepFakeFace (DFF)
* **Hugging Face Repo:** `OpenRL/DeepFakeFace`  
* **Code & Paper:** `https://github.com/OpenRL-Lab/DeepFakeFace` | Song et al., arXiv:2309.02218 (*Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models*).
* **Contents:** 4 zip archives (30,000 images each, ~5 GB total):
  * `wiki.zip` (`label=0`, `generator="wiki"`): Real celebrity faces from IMDB-WIKI (~1.8 GB).
  * `inpainting.zip` (`label=1`, `generator="inpainting"`): Stable Diffusion Inpainting (~1.1 GB).
  * `insight.zip` (`label=1`, `generator="insight"`): InsightFace face-swap (~1.1 GB).
  * `text2img.zip` (`label=1`, `generator="text2img"`): Stable Diffusion v1.5 (~1.1 GB).
* **Important Caveat:** `text2img.zip` is generated from text prompts rather than pixel-editing a real face—do **not** claim pixel-aligned real/fake pairs without verifying. Verify the exact license on the Hugging Face dataset card on Day 1.

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="OpenRL/DeepFakeFace",
    repo_type="dataset",
    local_dir="/content/dff_raw"
)
```

### 2.2 Cross-Dataset Benchmark 1 (GAN Domain Shift): Kaggle 140k
* **Source:** Kaggle `xhlulu/140k-real-and-fake-faces` (free Kaggle API token, no approval form).
* **Contents:** $256 \times 256$ JPEG images of real FFHQ faces and StyleGAN fakes.
* **Usage:** Zero-shot evaluation on a fixed 10k–20k stratified subsample (5k–10k in 1-Day Sprint). Because these are pre-compressed $256\text{-px}$ JPEGs, saving crops as PNG does **not** align their compression history with DFF; treat as out-of-domain shift.

### 2.3 Cross-Dataset Benchmark 2 (Modern Generators): OpenFake
* **Source:** `ComplexDataLab/OpenFake` on Hugging Face (public, CC-BY-NC-4.0 non-commercial license).
* **Usage:** On Day 1, inspect the Hugging Face dataset card to verify and **pin** the exact revision and config/split names (e.g., `v2` / `core` or `opensource` test split holding out 2024–2026 generators). Stream until collecting a fixed 2k–5k balanced face-cropped evaluation slice.
* **Mandatory Bias Logging:** OpenFake contains general web imagery (events, memes, scenes), so face filtering introduces selection bias. Log the face-detection discard rate **separately for real and fake images**.

---

## 3. Google Colab Storage, Compute & Persistence Rules

1. **Local SSD Staging Only:** 120k lossless $224 \times 224$ PNGs require **~10–14 GB** (~3.5–5 GB for the 40k sprint). Never unpack loose image files onto Google Drive. Keep `/content/dff_raw` and `/content/dff_png` on Colab's local SSD.
2. **Drive Persistence After Every Run:** Mount Google Drive (`/content/drive/MyDrive/deepfake_project/`) and save the following immediately after every run:
   * `metadata.csv`
   * `checkpoints/{exp_id}_{model}_{seed}.pt`
   * `preds/{exp_id}_{model}_{seed}.npz` (raw test logits/probabilities + labels + generator IDs)
   * `metrics.csv` and `configs/{exp_id}.yaml`
3. **Avoid Idle Burn:** Run downloads, EDA, and plotting on CPU/T4; switch to L4/A100 only for training. End long training notebooks with:
   ```python
   from google.colab import runtime
   runtime.unassign()
   ```
4. **Throughput Check:** Benchmark 1 epoch of PNG decoding + Albumentations on Day 1 to tune `num_workers` and `pin_memory=True` for Colab's CPU core count.

---

## 4. Step-by-Step Pipeline Specification

### Step 1: Download, Forensic EDA & Metadata-Shortcut Audit (E0)
* Unzip DFF into `/content/dff_raw/{wiki,inpainting,insight,text2img}`.
* Record image counts, original width/height distributions, file formats, and file sizes per class.
* **E0 Metadata-Only Shortcut Baseline:** Train a Logistic Regression and/or LightGBM classifier using *only* `[orig_w, orig_h, file_size_bytes, file_format]` to predict `label` (0 vs. 1). Report its ROC-AUC. If $\text{AUC} \gg 0.50$, explicitly document the format/resolution shortcut.

### Step 2: Master Metadata Table & Zero-Leakage Split
* Build `metadata.csv` with columns: `path`, `label`, `generator`, `source_id`, `orig_w`, `orig_h`, `file_size`, `file_format`, `split`.
* `source_id` is the base filename linking variants derived from the same source.
* Split **70% train / 15% val / 15% test** strictly by `source_id` across all four classes (never by random row).
* **Mandatory Unit Test (`test_splits.py`):**
  ```python
  assert len(set(train_ids) & set(val_ids)) == 0
  assert len(set(train_ids) & set(test_ids)) == 0
  assert len(set(val_ids) & set(test_ids)) == 0
  ```

### Step 3: Fast Face Cropping & Lossless PNG Preprocessing
* **Detector:** Use **OpenCV YuNet** (`cv2.FaceDetectorYN`) or GPU-batched **RetinaFace** (avoid slow unbatched CPU MTCNN).
* **Crop:** Expand detected bounding box by a $1.3\times$ margin. If detection fails, fall back to a centered square crop and **log the fallback rate per class**.
* **Save:** Resize to $224 \times 224$ and save as **lossless PNG** in `/content/dff_png/`.
* **Forensic Caveat:** Lossless PNG prevents *adding* new uniform JPEG block artifacts on disk, but it does **not** erase pre-existing compression history (e.g., web-scraped JPEG traces in `wiki`) or resize-ratio interpolation traces (downscaling variable-size reals vs. fixed-size fakes).
* **Optional Ablation (if time permits):** Run one no-resize native-resolution $224 \times 224$ center-crop ablation on a subset to quantify interpolation effects on the DCT branch.

### Step 4: Dataloader, Branch-Specific Normalization & Imbalance Control
* **Three Distinct Normalizations (CRITICAL — DO NOT MIX):**
  1. **Spatial CNNs (EfficientNet-B0, ResNet-50, Spatial Branch):** ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
  2. **2D DCT Frequency Branch:** Un-normalized $[0, 1]$ RGB converted to 1-channel grayscale luminance. **Never** pass ImageNet-normalized tensors into the DCT.
  3. **Frozen CLIP ViT-L/14:** Use `open_clip`'s native `preprocess` transform (CLIP mean/std) and **consistently L2-normalize** embeddings for both train and test.
* **Augmentations (Albumentations):**
  * *Standard runs (E1, E2, E3, E7):* Horizontal flip ($p=0.5$) + mild color jitter.
  * *Distortion-augmented run (E5):* Add on-the-fly random JPEG (`quality_range=(30, 95)`), Gaussian blur, Gaussian noise, and random down-up resize.
* **Class Imbalance (PICK ONE ONLY):** DFF is 25% real / 75% fake (1:3).
  * For CNNs: Use **either** `WeightedRandomSampler` **or** `pos_weight` in `BCEWithLogitsLoss`—**never both**.
  * For Frozen CLIP linear probe: Use `class_weight='balanced'` in `LogisticRegression` (or equivalent single weighting).

---

## 5. Exact Model Architectures

### 5.1 Baselines
1. **EfficientNet-B0 (`timm`):** ImageNet-pretrained, `num_classes=1`, AdamW (`lr=1e-4`, `weight_decay=1e-4`), cosine schedule, AMP (`bfloat16` on A100/L4, `float16` on T4), 8–10 epochs, early stopping on validation AUC.
2. **ResNet-50 (`timm`):** Same training recipe as EfficientNet-B0 (Track A only; optional in Track B).
3. **Frozen CLIP ViT-L/14 Linear Probe (`open_clip`, UnivFD):** Extract and cache 768-dim L2-normalized image embeddings once using `open_clip` `preprocess`. Train a regularized `LogisticRegression(class_weight='balanced', max_iter=1000)` on top. *(Note in report: cached embeddings receive no flip/color-jitter augmentation, creating a small augmentation asymmetry vs. CNNs.)*

### 5.2 Position-Preserving 2D DCT Dual-Branch CNN (~4.9M Parameters)

* **Spatial Branch (RGB Stream):**
  * Input: ImageNet-normalized RGB $(B, 3, 224, 224)$.
  * Backbone: Pretrained `timm` `efficientnet_b0` (head removed).
  * Final conv feature map: $(B, 1280, 7, 7)$ $\leftarrow$ **hook this layer for Grad-CAM**.
  * Global Average Pooling $\to f_{\text{spatial}} \in \mathbb{R}^{B \times 1280}$.
  * Aux Head (training only): `Linear(1280, 1)` $\to \hat{y}_{\text{spatial}}$.

* **Frequency Branch (Position-Preserving 2D DCT Stream):**
  * Input: Un-normalized $[0, 1]$ grayscale $(B, 1, 224, 224)$. *(Note in report: grayscale-only DCT discards chroma channels Cb/Cr as a deliberate simplification.)*
  * Transform: `torch_dct.dct_2d(x, norm='ortho')` $\to \log(|X| + 10^{-6}) \to$ per-sample z-score normalization (or `InstanceNorm2d(1)`).
  * Conv Encoder (4 strided blocks):
    * `Conv2d(1, 32, k=3, s=2, p=1)` + `BN` + `ReLU` $\to (B, 32, 112, 112)$
    * `Conv2d(32, 64, k=3, s=2, p=1)` + `BN` + `ReLU` $\to (B, 64, 56, 56)$
    * `Conv2d(64, 128, k=3, s=2, p=1)` + `BN` + `ReLU` $\to (B, 128, 28, 28)$
    * `Conv2d(128, 256, k=3, s=2, p=1)` + `BN` + `ReLU` $\to (B, 256, 14, 14)$
  * Position-Preserving Pooling (preserves 16 low/mid/high frequency regions instead of collapsing via GAP):
    * `Conv2d(256, 64, k=1)` + `BN` + `ReLU` $\to (B, 64, 14, 14)$
    * `AdaptiveAvgPool2d((4, 4))` $\to (B, 64, 4, 4)$
    * `Flatten()` $\to (B, 1024) \to$ `Linear(1024, 256)` + `ReLU` $\to f_{\text{freq}} \in \mathbb{R}^{B \times 256}$.
  * Aux Head (training only): `Linear(256, 1)` $\to \hat{y}_{\text{freq}}$.

* **Fusion Head & Loss:**
  * Concatenate $[f_{\text{spatial}} \,\|\, f_{\text{freq}}] \to (B, 1536) \to$ `LayerNorm(1536)` $\to$ `Linear(1536, 256)` + `ReLU` + `Dropout(0.3)` $\to$ `Linear(256, 1)` $\to \hat{y}_{\text{main}}$.
  * Total Training Loss ($\lambda = 0.2$):
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\hat{y}_{\text{main}}, y) + 0.2\,\mathcal{L}_{\text{BCE}}(\hat{y}_{\text{spatial}}, y) + 0.2\,\mathcal{L}_{\text{BCE}}(\hat{y}_{\text{freq}}, y)$$

---

## 6. Evaluation Protocol, Statistical Rigor & Exact Distortion Grid

* **Primary Metrics:** ROC-AUC and Equal Error Rate (EER) computed on continuous probabilities/logits; plus Accuracy, F1, and confusion matrix.
* **Statistical Rigor:**
  * Report **mean $\pm$ std** across 3 seeds where applicable.
  * Compute **1,000-sample bootstrap 95% confidence intervals** on test-set ROC-AUC for every experiment (fast on CPU from saved `.npz` predictions).
  * Explicitly label all single-seed runs as *indicative/exploratory*.
* **Strict LOGO Protocol (E3):**
  * **Seen-Only Validation:** Early stopping, checkpoint selection, and threshold tuning ($\tau_{\text{val}}$) **must** use validation data from the *two seen fake generators + validation `wiki` reals only*. Never peek at the held-out generator.
  * **Test Set:** Evaluate on the held-out fake generator paired with the **held-out `test` split of `wiki` reals** (zero `source_id` overlap).
  * **Per-Fold Reporting (NEVER AVERAGE):** Report all 3 folds individually. Holding out `insight` (face-swap) tests cross-paradigm transfer (diffusion $\to$ face-swap), which is structurally distinct from holding out `text2img` or `inpainting`.
  * **Calibration Shift Check:** Report Accuracy/F1 at both the seen-validation threshold ($\tau_{\text{val}}$) and the **oracle test threshold** ($\tau_{\text{oracle}}$) to separate representation quality from threshold miscalibration.
* **Real-vs-Real Sanity Check (Part of E6):**
  * Because all DFF reals come from `wiki` (IMDB-WIKI), score DFF-trained models on **Kaggle FFHQ reals** and **OpenFake reals** and report the **False Positive Rate (FPR)** at $\tau_{\text{val}}$. High FPR indicates the model learned *"not an IMDB-WIKI JPEG"* rather than *"deepfake."*
* **Exact Fixed Distortion Grid (E4):** Pre-generate once on the DFF test set and reuse across all models:
  * **JPEG Compression:** $q \in \{90, 70, 50, 30\}$
  * **Gaussian Blur:** $\sigma \in \{0.5, 1.0, 2.0\}$
  * **Additive Gaussian Noise:** $\sigma \in \{0.01, 0.03, 0.05\}$ (on $[0, 1]$ pixel scale)
  * **Down-Up Resize:** scale $\in \{0.75, 0.50, 0.25\}$ (bilinear downscale, bicubic upscale back to $224 \times 224$)

---

## 7. Experiment Matrix

| ID | Experiment | Track A (Full) | Track B (1-Day Sprint) | Primary Question Answered |
| :--- | :--- | :--- | :--- | :--- |
| **E0** | Metadata-only shortcut baseline | Yes | Yes | Do format/resolution shortcuts leak the label? |
| **E1** | In-domain baselines (EffNet-B0, ResNet-50, Frozen CLIP) | EffNet (3s), ResNet (1s), CLIP | EffNet (1s), CLIP | In-domain sanity check (expect ceiling near 1.0) |
| **E2** | Dual-Branch CNN on same DFF split | 3 seeds | 1 seed | In-domain comparison vs. E1 |
| **E3** | 3-Fold LOGO (EffNet-B0, CLIP, Dual-Branch; per-fold) | 3 seeds | 1 seed | Unseen-generator generalization (AUC, EER, $\tau_{\text{val}}$ vs. $\tau_{\text{oracle}}$) |
| **E4** | Fixed distortion grid inference on E1/E2 models | Yes | Yes | Robustness to JPEG, blur, noise, resize |
| **E5** | Distortion-augmented retraining + E4 re-eval | 1 seed | Optional | Does augmentation close the robustness gap? |
| **E6** | Cross-dataset (Kaggle 140k + OpenFake) + **Real-vs-Real FPR** | Yes | Yes | Domain shift, modern generators, & real-class confounding |
| **E7** | Ablations: Spatial-only, Freq-only, Fusion $\pm$ aux loss | 1 seed (50k) | Freq-only + No-Aux (1s) | Contribution of frequency branch & aux heads |
| **E8** | Grad-CAM, mean 2D log-magnitude spectra, & Gradio demo | Yes | Yes | Visual/spectral evidence & live single-image inference |
| **E9** | **Novelty: Spectrum-Gated Frozen CLIP + YCbCr 2D DCT Hybrid + Forensic Debiasing** | 3 seeds (in-domain) + E3 LOGO + E4 + E6 | Optional (1s) | Does spectrum-aware gating + chroma DCT + grayscale debiasing improve unseen-generator generalization, distortion robustness, & Real-vs-Real FPR simultaneously? |

---

## 7.5 Publishable Novelty Specification (E9 — Built Directly on Top of E0–E2)

**Zero redoing of Steps 1–5 / E0–E2:** All already-trained E1 & E2 models serve as the exact baseline comparison table.

### Motivation Grounded in Our Real Empirical Findings
1. **Forensic Shortcut Discovery (Already Proven in Step 1 / E0):** Raw `OpenRL/DeepFakeFace` metadata achieves **1.0000 ROC-AUC** (`LightGBM`), and **9.5% of real photos (`2,840 / 30,000`) are grayscale (`L`) vs. `0%` of fakes** — an undocumented color-mode confounder that inflates in-domain accuracy while risking high **Real-vs-Real FPR** on external datasets.
2. **Complementary Blind Spots:** Frozen CLIP ViT-L/14 captures generator-agnostic semantics (strong on unseen generators) but is blind to pixel-level frequency traces; 2D DCT CNNs capture subtle forensic spectra (E2 cut EfficientNet-B0 EER by 36%: `3.96% -> 2.54%`) but static grayscale fusion degrades when JPEG compression or blur wipes out high frequencies (E4) and discards chroma (`Cb/Cr`) traces.

### E9 Architecture: Spectrum-Gated CLIP + YCbCr Position-Preserving 2D DCT (~1.2M Trainable Params)
* **Semantic Stream (Frozen):** Pre-cached 768-dim L2-normalized CLIP ViT-L/14 embedding $f_{\text{clip}} \in \mathbb{R}^{B \times 768}$ (frozen backbone preserves zero-shot generalization; projected via `Linear(768, 256) + LayerNorm + GELU`).
* **Chroma-Aware Frequency Stream (Trainable):** Un-normalized $[0, 1]$ RGB converted to **3-channel YCbCr** $(B, 3, 224, 224) \to$ per-channel orthonormal 2D DCT-II $\to \log(|X| + 10^{-6}) \to$ per-sample z-score $\to$ 4-block strided CNN + `1×1` conv + `AdaptiveAvgPool2d((4, 4))` $\to f_{\text{ycbcr\_dct}} \in \mathbb{R}^{B \times 256}$.
* **Spectrum-Aware Per-Sample Gating Module (Novelty Core):**
  * Computes compact radial band-energy descriptors (low / mid / high-frequency log-energy ratios across Y, Cb, Cr) from the raw DCT spectrum $s(x) \in \mathbb{R}^{B \times 9}$.
  * Small MLP predicts a per-image reliability gate $\alpha(x) = \sigma(\text{MLP}(s(x))) \in (0, 1)^{B \times 256}$ (or scalar $\alpha(x) \in (0, 1)$ for interpretability):
    $$f_{\text{fused}} = (1 - \alpha(x)) \odot f_{\text{clip\_proj}} + \alpha(x) \odot f_{\text{ycbcr\_dct}}$$
  * *Hypothesis:* trusts the YCbCr DCT branch on clean images and shifts weight to the Frozen CLIP stream when distortions destroy high-frequency energy (verifiable by plotting mean $\alpha(x)$ across E4 severities).
  * **Measured outcome (not supported):** $\alpha(x)$ does not collapse but is nearly constant (`e9_full` 0.235–0.257 across all 13 distortions); in `e9_b` it moves toward DCT (0.30 → 0.38) under noise/blur. The gate acts as a learned fixed mixing weight rather than an adaptive reliability switch.
* **Forensic Debiasing Training Recipe:**
  * Add random grayscale matching (`ToGray(p=0.10)`) to neutralize the discovered 9.5% grayscale-real confounder in `wiki`, paired with on-the-fly distortion augmentation (`JPEG 30–95`, blur, noise, resize).
  * **CRITICAL Implementation Guard:** Whenever on-the-fly augmentations (`ToGray` or distortions in `E9-full`) or distorted test inputs (E4) are active, pass the augmented/distorted image through the **frozen CLIP ViT-L/14 encoder under `torch.no_grad()`** so both branches see the exact same input (never mix clean cached CLIP embeddings with distorted DCT inputs!). Clean cached CLIP embeddings are used only for unaugmented runs (`E9-a`, `E9-b`, and clean E1/E3 CLIP probes).
  * Auxiliary losses ($\lambda = 0.2$) on both streams + single `pos_weight` imbalance control.
* **Mandatory E9 Component Ablation (Reviewer-Proofing):**
  * `E9-a`: Frozen CLIP + Grayscale DCT (static concat — isolates semantic+frequency fusion alone).
  * `E9-b`: Frozen CLIP + YCbCr DCT + Spectrum Gate $\alpha(x)$ (isolates chroma DCT + adaptive gating without debiasing).
  * `E9-full`: Frozen CLIP + YCbCr DCT + Spectrum Gate $\alpha(x)$ + Forensic Debiasing (`ToGray(p=0.10)` + distortion aug).
* **Statistical Significance & Gate Verification (Zero GPU Cost, High Reviewer Impact):**
  * Compute **paired bootstrap $p$-values** (1,000 paired resamples on shared test indices from saved `.npz` files) and **McNemar's test** comparing `E9-full` vs. `E1` / `E2` / `E5` across E3, E4, and E6.
  * Verify **non-collapse of $\alpha(x)$**: report mean $\pm$ std of $\alpha(x)$ across clean vs. JPEG $q \in \{90, 70, 50, 30\}$ and blur $\sigma \in \{0.5, 1.0, 2.0\}$ to confirm adaptive down-weighting of the frequency branch under severe distortion.
* **Falsifiable Evaluation Claims:** Compare E9 directly against E1 (EffNet-B0, ResNet-50, Frozen CLIP), E2 (Static Grayscale Dual-Branch), and E5 (Distortion-Augmented CNNs) on:
  1. **E4 Distortion Grid** (plus plot of learned gate $\alpha(x)$ vs. JPEG quality / blur $\sigma$),
  2. **E3 3-Fold LOGO** (unseen generator generalization, per-fold),
  3. **E6 Kaggle 140k + OpenFake + Real-vs-Real FPR** (proving debiasing lowers false alarms on unseen real photos).

---

## 8. Agent Verification Checklist (Run Before Reporting Any Number)

- [x] `test_splits.py` passes with zero `source_id` overlap across train/val/test *(Verified on real 120k `metadata.csv`)*
- [x] E3 LOGO validation loader contains zero images from the held-out generator *(Verified by `tests/test_logo.py` on real 120k `metadata.csv`)*
- [x] Three separate normalizations verified: ImageNet (RGB CNNs), un-normalized `[0, 1]` grayscale/YCbCr (DCT), `open_clip` `preprocess` + L2 norm (CLIP) *(Verified by `tests/test_step4_step5.py` & `tests/test_e9.py`)*
- [x] Only **one** imbalance correction is active (`WeightedRandomSampler` OR `pos_weight`, never both) *(XOR-enforced in `src/data/datasets.py`)*
- [x] `model.eval()` and `torch.no_grad()` are active during all validation and test loops.
- [x] Test predictions (`.npz`) are saved for bootstrap 95% CI calculation *(All E0–E9 `.npz` persisted in `outputs/deepfake_project/preds/`)*
- [x] OpenFake face-detection discard rates are logged separately for real and fake classes *(Saved in `eda/e6_openfake_discard_log.json`: `94.88%` real vs `32.43%` fake)*
- [x] Real-vs-Real FPR on Kaggle FFHQ reals and OpenFake reals is computed and reported *(Saved in `eda/e6_cross_dataset_results.csv` & `eda/e9_cross_dataset_results.csv`)*
- [x] E9 learned gate $\alpha(x)$ distribution plotted across E4 distortion levels *(Saved in `eda/e9_gate_alpha_vs_distortion.png`, confirming non-collapse)*
- [x] Gradio live inference cell tested on sample real and fake images *(8/8 verified via `scripts/run_e8_explainability.py`, logged in `eda/e8_gradio_test_log.json`)*

---

## 9. Live Progress & Ordered Remaining Execution Roadmap (Track A)

### Completed & Verified — All Experiments E0–E9 Executed (`131.53` Colab Units Remaining)

> [!IMPORTANT]
> **Protocol deviation:** E3 LOGO was run with **1 seed (`42`)** for all models (user-approved "Option B") instead of the Track A 3 seeds for EffNet-B0 & Dual-Branch. All E3 numbers are labeled *indicative* with bootstrap 95% CIs. See `results/results_summary.md` Sections 9–10 for honest hypothesis outcomes and caveats.
* **Steps 1–3 (Colab):** 120,000 real DFF images verified (`0` corrupt), pinned DFF & OpenFake SHAs/licenses, E0 shortcut baseline (`LogReg AUC = 0.9733`, `LightGBM AUC = 1.0000`, 9.5% grayscale-real confounder discovered), zero-leakage `metadata.csv` (`84k/18k/18k`), YuNet 120k lossless PNG preprocessing (`1.15%–1.52%` fallback per class, `528.85 img/s` decode).
* **Steps 4–5 + E1 & E2 (Colab L4, 8/8 runs synced & audited):**
  * E1 Frozen CLIP ViT-L/14 (`s42`, *indicative*): `AUC = 0.9917 [0.9907, 0.9926]`, `EER = 4.53%` (+ 120k embeddings cached).
  * E1 EfficientNet-B0 (`3 seeds`): `AUC = 0.9935 ± 0.0003`, `EER = 3.96% ± 0.17%`.
  * E1 ResNet-50 (`s42`, *indicative*): `AUC = 0.9959 [0.9952, 0.9966]`, `EER = 3.00%`.
  * E2 Static 2D DCT Dual-Branch (`3 seeds`): `AUC = 0.9969 ± 0.0001`, `EER = 2.54% ± 0.04%`.
* **E3 (Strict 3-Fold LOGO — ALL 15/15 Models Complete & Audited, Per-Fold, Never Averaged):**
  * **Fold 1 (`inpainting`):** `e9_b` **`0.9986`** (EER `1.88%`) > `clip_vit_l14` `0.9962` > `e9_full` `0.9951` > `dual_branch` `0.9865` > `efficientnet_b0` `0.9707`.
  * **Fold 2 (`insight`):** `e9_b` **`0.9791`** (EER `7.33%`) > `e9_full` `0.9668` > `clip_vit_l14` `0.9657` > `dual_branch` `0.8773` > `efficientnet_b0` `0.8470`.
  * **Fold 3 (`text2img`):** `e9_b` **`0.9863`** (EER `6.04%`) > `dual_branch` `0.9769` > `e9_full` `0.9675` > `efficientnet_b0` `0.9534` > `clip_vit_l14` `0.9529`.
* **E4 (13-Condition Distortion Grid) & E6 (Kaggle 140k + OpenFake + Real-vs-Real FPR):** 100% completed for all 8 E1/E2 models + E5 + E9.
* **E5 (Distortion-Augmented Retraining + E4 Re-eval):** 100% completed (`E5_dual_branch_distaug_42` beat `E5_efficientnet_b0_distaug_42` on 13/13 distortions, jumping `0.5049 -> 0.9879` on `noise_s0.05`).
* **E7 (4 Ablations on 50k Zero-Leakage Subset):** 100% completed (`freq_only 0.8136 < spatial_only 0.9802 < fusion_no_aux 0.9929 < fusion_with_aux 0.9937`).
* **E8 (Explainability, Publication Package & Live Gradio Demo):** 100% completed (`e8_gradcam_overlays.png`, `e8_mean_dct_spectra_ycbcr.png`, `combined_e4_e5_e9_robustness.png`, `results/results_summary.md`, `app.py` verified 8/8 live predictions, 10/10 Section 8 checklist items passed).
* **E9 (Publishable Novelty — 3-Seed `e9_b` & `e9_full` + `e9_a` + E4 + Gate $\alpha(x)$ + E6 + Paired Significance Tests):** 100% completed & synced:
  * **Clean DFF Test (18k):** **`e9_b` `0.9980 ± 0.0001` (EER `2.12% ± 0.03%` — #1 overall!)**, `e9_a` `0.9977` (1s), `e9_full` `0.9945 ± 0.0002` (EER `3.46% ± 0.12%`).
  * **E4 13 Distortions:** `e9_full` maintains **`>= 0.9700` AUC across all 13/13 distortions** (`jpeg_q30 0.9700`, `blur_s2.0 0.9756`, `noise_s0.05 0.9756`, `resize_0.25 0.9733`).
  * **E6 Cross-Dataset Zero-Shot:** **`e9_b` reaches `0.7880` AUC on Kaggle 140k** (`+5.42%` over Frozen CLIP, `+31%` over CNNs, **`1.71%` Real-vs-Real FPR**); `e9_full` reaches **`0.5470` AUC on OpenFake**.