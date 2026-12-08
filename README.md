# Deepfake Image Detection: Forensic Shortcuts, Cross-Generator Generalization & Spectrum-Gated Hybrid Fusion

An empirical study and local forensic inspection workbench evaluating spatial CNNs, position-preserving 2D DCT frequency networks, frozen vision-language representations (`CLIP ViT-L/14`), and a lightweight **Spectrum-Gated Frozen CLIP + YCbCr 2D DCT Hybrid** (~1.2M trainable parameters) across **120,000 face images**, unseen-generator leave-one-generator-out (LOGO) splits, 13 post-processing distortions, and external cross-dataset benchmarks.

---

## Key Empirical Findings

1. **Dataset Metadata Shortcuts (`E0`):** Raw metadata from `OpenRL/DeepFakeFace` (`orig_w`, `orig_h`, `file_size`, `file_format`) separates real vs. fake with **`1.0000` ROC-AUC** (`LightGBM`) because all 90,000 synthetic images are fixed `512×512` RGB JPEGs while web `wiki` reals vary in resolution and **9.5% (`2,840 / 30,000`) are grayscale (`L`) vs. `0%` of fakes**.
2. **Frequency vs. Semantic Crossover (`E4`):** Clean-trained 2D DCT CNNs excel on clean faces (`0.9969` AUC) but **collapse to random chance (`0.5049` AUC) under Gaussian noise ($\sigma = 0.05$)**, whereas Frozen CLIP ViT-L/14 retains **`0.9249` AUC**.
3. **Chroma Spectral Fingerprints (`E8`):** Mean 2D log-magnitude YCbCr DCT spectra (2,000 test images) reveal opposite luminance (`Y`) artifacts across generators (`insight` smoothing vs. `text2img` high-frequency excess) alongside a **consistent `+1.0` log-magnitude chroma (`Cb`/`Cr`) energy surge across all three fake generators**, motivating 3-channel YCbCr DCT over grayscale DCT.
4. **Spectrum-Gated Hybrid Generalization (`E9`):**
   * **In-domain (18k test, 3 seeds):** `E9-b` (`CLIP + YCbCr DCT + Gate`) achieves **`0.9980 ± 0.0001` ROC-AUC** (`2.12% ± 0.03%` EER), cutting EER by **46.5%** vs. EfficientNet-B0 (`3.96%`) and **16.5%** vs. Static Dual-Branch (`2.54%`).
   * **Unseen-Generator 3-Fold LOGO (`E3`):** `E9-b` ranks **#1 on all 3/3 held-out generators** (`inpainting: 0.9986`, `insight: 0.9791`, `text2img: 0.9863`), outperforming EfficientNet-B0, Dual-Branch, and Frozen CLIP on every fold (paired bootstrap $p = 0.001$).
   * **Distortion Robustness (`E4`/`E5`/`E9`):** `E9-full` (trained with grayscale + distortion augmentation) maintains **`≥ 0.9700` ROC-AUC across all 13/13 distortions** (`noise_s0.05: 0.9756`, `resize_0.25: 0.9733`, `blur_s2.0: 0.9756`, `jpeg_q30: 0.9700`).
   * **Cross-Dataset Zero-Shot (`E6`):** Pure CNNs collapse below `0.48` AUC on Kaggle 140k (StyleGAN), whereas `E9-b` reaches **`0.7880` ROC-AUC** with **`1.71%` Real-vs-Real FPR** (`+0.0542` over Frozen CLIP, $p = 0.001$).

---

## Core Results Summary

### 1. In-Domain Clean Test Set (`OpenRL/DeepFakeFace`, 18,000 Test Images, Zero `source_id` Overlap)

| Model | Seeds | ROC-AUC | EER | Acc@$\tau_{\text{val}}$ |
| :--- | :---: | :---: | :---: | :---: |
| Frozen CLIP ViT-L/14 Linear Probe | 1 *(indic.)* | `0.9917` | `4.53%` | `95.46%` |
| EfficientNet-B0 | 3 (`42–44`) | `0.9935 ± 0.0003` | `3.96% ± 0.17%` | `95.84% ± 0.46%` |
| ResNet-50 | 1 *(indic.)* | `0.9959` | `3.00%` | `96.83%` |
| Dual-Branch CNN (EffNet-B0 + Gray DCT) | 3 (`42–44`) | `0.9969 ± 0.0001` | `2.54% ± 0.04%` | `97.12% ± 0.01%` |
| **Spectrum-Gated Hybrid — Clean (`E9-b`)** | **3 (`42–44`)** | **`0.9980 ± 0.0001`** | **`2.12% ± 0.03%`** | **`97.85% ± 0.10%`** |
| **Spectrum-Gated Hybrid — Robust (`E9-full`)** | **3 (`42–44`)** | `0.9945 ± 0.0002` | `3.46% ± 0.12%` | `96.46% ± 0.33%` |

### 2. Strict 3-Fold Leave-One-Generator-Out (`E3`, Seen-Only Validation, Per-Fold Reporting)

| Held-Out Generator | EfficientNet-B0 | Dual-Branch CNN | Frozen CLIP | Hybrid Robust (`E9-full`) | **Hybrid Clean (`E9-b`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Inpainting** *(SD Inpainting)* | `0.9707` | `0.9865` | `0.9962` | `0.9951` | **`0.9986`** *(EER 1.88%)* |
| **Insight** *(Face-Swap)* | `0.8470` | `0.8773` | `0.9657` | `0.9668` | **`0.9791`** *(EER 7.33%)* |
| **Text2Img** *(SD v1.5)* | `0.9534` | `0.9769` | `0.9529` | `0.9675` | **`0.9863`** *(EER 6.04%)* |

### 3. Visual Evidence

![Distortion Robustness Comparison](results/figures/combined_e4_e5_e9_robustness.png)

![Mean YCbCr 2D DCT Spectra](results/figures/e8_mean_dct_spectra_ycbcr.png)

Full tables (including all 13 distortions, E6 cross-dataset Real-vs-Real FPR, E7 ablations, and 1,000-sample paired bootstrap / McNemar significance tests) are available in [results/results_summary.md](results/results_summary.md) and [results/tables/](results/tables/).

---

## Local Forensic Web Workbench

The repository includes a self-contained **FastAPI** web application (`app.py` + `web/`) with four tabs:
* **Inspect:** Upload or paste (`Ctrl+V`) any face image for calibrated Real/Fake inference, live post-processing distortion stress-testing (JPEG, blur, noise, resize), live spatial Grad-CAM overlays (for CNN checkpoints), 2D log-magnitude DCT spectra, cross-model comparison, and session history.
* **Benchmarks:** Interactive viewer for all 8 verified CSV result tables.
* **Figures:** Full-resolution gallery of all 6 publication figures.
* **Methodology:** Architecture breakdown, honest hypothesis scorecard, and limitations.

### Setup & Launch

```bash
# 1. Install PyTorch (CPU build for fast local inference)
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# 2. Install remaining dependencies
pip install "numpy<2" timm open_clip_torch albumentations opencv-python-headless fastapi uvicorn python-multipart pillow

# 3. Launch the local web workbench
python app.py
```

Open **`http://127.0.0.1:7860`** in your browser.
*(Dual-Branch CNN checkpoints run completely offline; selecting a CLIP-based Hybrid model for the first time downloads and caches the frozen OpenAI CLIP ViT-L/14 weights once.)*

---

## Repository Structure

```text
├── app.py                     # FastAPI forensic workbench server & verified inference engine
├── web/                       # Clean HTML/CSS/JS 4-tab frontend (Inspect, Benchmarks, Figures, Methodology)
├── src/
│   ├── config.py              # Configuration & environment loader
│   ├── persistence.py         # Checkpoints, predictions (.npz), and metrics.csv logging
│   ├── data/                  # Pinned dataset download, E0 EDA, zero-leakage splits, YuNet cropping, LOGO
│   ├── models/                # EfficientNet-B0, ResNet-50, CLIP probe, Dual-Branch DCT, Spectrum-Gated Hybrid
│   ├── train/                 # Training engine (AMP, single imbalance control, early stopping)
│   └── eval/                  # Bootstrap CIs, E4 distortions, E6 cross-dataset, paired bootstrap & McNemar tests
├── scripts/                   # Reproducible CLI runners for E0–E9 and report generation (build_report.py)
├── results/
│   ├── results_summary.md     # Complete empirical report with tables, figures, & honest caveats
│   ├── tables/                # 8 CSV tables (E0–E9 metrics & paired significance tests)
│   └── figures/               # 6 publication-ready figures
└── tests/                     # Unit tests for split zero-leakage, LOGO isolation, normalizations, & architectures
```

---

## Limitations & Scientific Caveats

* **Open-World Modern Generators:** All models trained on `DeepFakeFace` remain near chance on `ComplexDataLab/OpenFake` (`0.547–0.579` ROC-AUC) and should not be deployed on unseen 2024–2026 commercial generators without retraining on modern synthetic data.
* **OpenFake Selection Bias:** Face detection discarded `94.88%` of OpenFake real images vs. `32.43%` of fakes; the 2,000-image face slice is not representative of general OpenFake imagery.
* **Gate & Debiasing Nuance:** The spectrum gate $\alpha(x)$ stays non-collapsed across all 13 distortions but acts as a stable learned mixing weight (`0.235–0.257` in `E9-full`) rather than dynamically shifting toward zero under noise; grayscale/distortion debiasing (`E9-full`) improves distortion robustness and OpenFake AUC (`0.487 → 0.547`) but increases Real-vs-Real FPR relative to `E9-b`.
* **Single-Seed Exploratory Runs:** ResNet-50, Frozen CLIP, E5, E7, `E9-a`, and E3 LOGO runs use a single seed (`42`) reported with 1,000-sample bootstrap 95% confidence intervals.
