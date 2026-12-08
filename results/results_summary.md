# Deepfake Image Detection — Track A Empirical Results Summary

> Auto-generated from `outputs/deepfake_project/metrics.csv` and `outputs/deepfake_project/eda/*` via `scripts/build_report.py`.

## 1. E0 Forensic Metadata Shortcut Discovery

Raw `OpenRL/DeepFakeFace` metadata alone separates real (`wiki`) vs fake (`inpainting`, `insight`, `text2img`) with **1.0000 ROC-AUC** (`LightGBM`) because all 90,000 fakes are fixed `512×512` RGB JPEGs while web `wiki` reals vary in resolution and **9.5% (`2,840 / 30,000`) are grayscale (`L`) vs. 0% of fakes**.

| Model             |   Seed |   ROC-AUC | 95% CI           | EER   | Acc@tau_val   |
|:------------------|-------:|----------:|:-----------------|:------|:--------------|
| metadata_logreg   |     42 |    0.9733 | [0.9691, 0.9773] | 4.96% | —             |
| metadata_lightgbm |     42 |    1      | [1.0000, 1.0000] | 0.00% | —             |

![E0 Forensic Distributions](figures/e0_forensic_distributions.png)

## 2. E1, E2, E5 & E9 In-Domain Clean Test Performance (18,000 DFF Test Images)

| Exp   | Model                   | Seeds           | ROC-AUC         | 95% CI                  | EER          | Acc@tau_val   | Gate alpha      |
|:------|:------------------------|:----------------|:----------------|:------------------------|:-------------|:--------------|:----------------|
| E1    | clip_vit_l14            | 1s (indicative) | 0.9917          | [0.9907, 0.9926]        | 4.53%        | 95.46%        | —               |
| E1    | efficientnet_b0         | 3 seeds         | 0.9935 ± 0.0003 | min 0.9924 / max 0.9945 | 3.96 ± 0.17% | 95.84 ± 0.46% | —               |
| E1    | resnet50                | 1s (indicative) | 0.9959          | [0.9952, 0.9966]        | 3.00%        | 96.83%        | —               |
| E2    | dual_branch             | 3 seeds         | 0.9969 ± 0.0001 | min 0.9963 / max 0.9975 | 2.54 ± 0.04% | 97.12 ± 0.01% | —               |
| E5    | efficientnet_b0_distaug | 1s (indicative) | 0.9909          | [0.9900, 0.9918]        | 4.73%        | 95.13%        | —               |
| E5    | dual_branch_distaug     | 1s (indicative) | 0.9950          | [0.9943, 0.9956]        | 3.43%        | 96.58%        | —               |
| E9    | e9_a                    | 1s (indicative) | 0.9977          | [0.9973, 0.9980]        | 2.37%        | 97.64%        | 0.5000          |
| E9    | e9_b                    | 3 seeds         | 0.9980 ± 0.0001 | min 0.9975 / max 0.9984 | 2.12 ± 0.03% | 97.85 ± 0.10% | 0.3217 ± 0.0169 |
| E9    | e9_full                 | 3 seeds         | 0.9945 ± 0.0002 | min 0.9936 / max 0.9954 | 3.46 ± 0.12% | 96.46 ± 0.33% | 0.2425 ± 0.0048 |

## 3. E4, E5 & E9 Fixed 13-Condition Distortion Robustness (ROC-AUC)

Static 2D DCT (`E2 dual_branch`) collapses to random chance under `noise_s0.05` (`0.5049`) while Frozen CLIP holds at `0.9249`. Our Spectrum-Gated Hybrid with Forensic Debiasing (`E9-full`) maintains **≥ 0.9700 ROC-AUC across all 13/13 distortions**.

| distortion_name   |   efficientnet_b0 |   clip_vit_l14 |   dual_branch |   dual_branch_distaug |   e9_b |   e9_full |
|:------------------|------------------:|---------------:|--------------:|----------------------:|-------:|----------:|
| jpeg_q90          |            0.9888 |         0.9682 |        0.9929 |                0.9944 | 0.9743 |    0.9907 |
| jpeg_q70          |            0.9714 |         0.9367 |        0.9737 |                0.9932 | 0.9378 |    0.987  |
| jpeg_q50          |            0.9435 |         0.9361 |        0.9355 |                0.9905 | 0.896  |    0.9823 |
| jpeg_q30          |            0.9101 |         0.8956 |        0.8993 |                0.9878 | 0.8768 |    0.97   |
| resize_0.75       |            0.9815 |         0.9824 |        0.9886 |                0.9945 | 0.992  |    0.9933 |
| resize_0.50       |            0.9652 |         0.9781 |        0.9657 |                0.9931 | 0.972  |    0.9912 |
| resize_0.25       |            0.8181 |         0.9319 |        0.8495 |                0.9562 | 0.8911 |    0.9733 |
| blur_s0.5         |            0.9887 |         0.984  |        0.9936 |                0.9945 | 0.9958 |    0.993  |
| blur_s1.0         |            0.9343 |         0.9656 |        0.9502 |                0.9923 | 0.9771 |    0.9898 |
| blur_s2.0         |            0.8457 |         0.9312 |        0.8813 |                0.9812 | 0.9205 |    0.9756 |
| noise_s0.01       |            0.9682 |         0.9602 |        0.9808 |                0.9944 | 0.9595 |    0.9861 |
| noise_s0.03       |            0.7879 |         0.9335 |        0.8684 |                0.9918 | 0.9057 |    0.9821 |
| noise_s0.05       |            0.4945 |         0.9249 |        0.5049 |                0.9879 | 0.8907 |    0.9756 |

![Combined E4 E5 E9 Robustness](figures/combined_e4_e5_e9_robustness.png)

![E9 Gate Alpha vs Distortion](figures/e9_gate_alpha_vs_distortion.png)

## 4. E6 Zero-Shot Cross-Dataset Generalization & Real-vs-Real FPR

* **OpenFake Asymmetric Face-Detection Discard Bias:** `94.88%` of reals discarded (`18,531/19,531`) vs. `32.43%` of fakes discarded (`480/1,480`).

| Dataset            | Model           | Seeds       | ROC-AUC         | EER           | Real-vs-Real FPR@tau_val   |
|:-------------------|:----------------|:------------|:----------------|:--------------|:---------------------------|
| kaggle_140k        | efficientnet_b0 | 3s          | 0.4105 ± 0.0181 | 56.31 ± 1.22% | 16.02 ± 3.18%              |
| kaggle_140k        | resnet50        | 1s (indic.) | 0.4778          | 51.79%        | 14.22%                     |
| kaggle_140k        | dual_branch     | 3s          | 0.3942 ± 0.0046 | 57.72 ± 0.32% | 9.66 ± 0.41%               |
| kaggle_140k        | clip_vit_l14    | 1s (indic.) | 0.7338          | 33.78%        | 19.04%                     |
| kaggle_140k        | e9_a            | 1s (indic.) | 0.7552          | 31.65%        | 4.80%                      |
| kaggle_140k        | e9_b            | 1s (indic.) | 0.7880          | 29.14%        | 1.71%                      |
| kaggle_140k        | e9_full         | 1s (indic.) | 0.6500          | 40.29%        | 11.49%                     |
| openfake_core_test | efficientnet_b0 | 3s          | 0.4422 ± 0.0170 | 55.42 ± 1.05% | 25.40 ± 3.90%              |
| openfake_core_test | resnet50        | 1s (indic.) | 0.4919          | 54.15%        | 27.60%                     |
| openfake_core_test | dual_branch     | 3s          | 0.4481 ± 0.0084 | 55.92 ± 0.78% | 21.00 ± 0.75%              |
| openfake_core_test | clip_vit_l14    | 1s (indic.) | 0.5789          | 44.35%        | 44.30%                     |
| openfake_core_test | e9_a            | 1s (indic.) | 0.4969          | 50.70%        | 39.10%                     |
| openfake_core_test | e9_b            | 1s (indic.) | 0.4871          | 50.20%        | 37.40%                     |
| openfake_core_test | e9_full         | 1s (indic.) | 0.5470          | 47.40%        | 42.70%                     |

## 5. E7 Architectural Ablation Study (50k Zero-Leakage Subset)

| Ablation Variant   |   ROC-AUC | 95% CI           | EER    | Acc@tau_val   |
|:-------------------|----------:|:-----------------|:-------|:--------------|
| freq_only          |    0.8136 | [0.8027, 0.8241] | 26.19% | 73.60%        |
| spatial_only       |    0.9802 | [0.9775, 0.9827] | 6.81%  | 92.36%        |
| fusion_no_aux      |    0.9929 | [0.9913, 0.9942] | 4.28%  | 95.40%        |
| fusion_with_aux    |    0.9937 | [0.9922, 0.9949] | 3.84%  | 95.72%        |

## 6. E3 Strict 3-Fold Leave-One-Generator-Out (Per-Fold, Never Averaged)

| Held-Out Generator   | Model           | Seeds       |   ROC-AUC | EER    | Acc@tau_val   | Acc@tau_oracle   |
|:---------------------|:----------------|:------------|----------:|:-------|:--------------|:-----------------|
| inpainting           | clip_vit_l14    | 1s (indic.) |    0.9962 | 3.17%  | 96.70%        | 97.00%           |
| inpainting           | efficientnet_b0 | 1s (indic.) |    0.9707 | 9.07%  | 89.20%        | 91.02%           |
| inpainting           | dual_branch     | 1s (indic.) |    0.9865 | 6.13%  | 92.40%        | 93.92%           |
| inpainting           | e9_b            | 1s (indic.) |    0.9986 | 1.88%  | 98.11%        | 98.24%           |
| inpainting           | e9_full         | 1s (indic.) |    0.9951 | 3.36%  | 96.41%        | 96.74%           |
| insight              | clip_vit_l14    | 1s (indic.) |    0.9657 | 9.89%  | 88.38%        | 90.47%           |
| insight              | efficientnet_b0 | 1s (indic.) |    0.847  | 23.66% | 62.72%        | 76.73%           |
| insight              | dual_branch     | 1s (indic.) |    0.8773 | 20.66% | 62.50%        | 79.52%           |
| insight              | e9_b            | 1s (indic.) |    0.9791 | 7.33%  | 89.84%        | 92.81%           |
| insight              | e9_full         | 1s (indic.) |    0.9668 | 9.39%  | 88.84%        | 90.78%           |
| text2img             | clip_vit_l14    | 1s (indic.) |    0.9529 | 12.07% | 82.34%        | 88.08%           |
| text2img             | efficientnet_b0 | 1s (indic.) |    0.9534 | 12.24% | 84.07%        | 87.96%           |
| text2img             | dual_branch     | 1s (indic.) |    0.9769 | 7.87%  | 88.88%        | 92.33%           |
| text2img             | e9_b            | 1s (indic.) |    0.9863 | 6.04%  | 90.17%        | 94.12%           |
| text2img             | e9_full         | 1s (indic.) |    0.9675 | 9.92%  | 87.16%        | 90.18%           |

## 7. Paired Bootstrap (1,000 Resamples) & Exact McNemar Significance Tests

### 7a. In-Domain Clean, E4 Distortions & E6 Cross-Dataset

| comparison                                 |   auc_a |   auc_b |   delta_auc |   delta_ci_low |   delta_ci_high |   boot_p |   mcnemar_n10 |   mcnemar_n01 |   mcnemar_p |
|:-------------------------------------------|--------:|--------:|------------:|---------------:|----------------:|---------:|--------------:|--------------:|------------:|
| Clean: e9_b vs E2 dual_branch              | 0.99801 | 0.99682 |     0.00119 |        0.00067 |         0.00168 | 0.000999 |           387 |           252 |    0        |
| Clean: e9_b vs E1 clip_vit_l14             | 0.99801 | 0.99165 |     0.00636 |        0.00564 |         0.00716 | 0.000999 |           552 |           118 |    0        |
| Clean: e9_b vs E9 e9_a (YCbCr+Gate)        | 0.99801 | 0.99769 |     0.00032 |        2e-05   |         0.00061 | 0.031968 |           184 |           144 |    0.031129 |
| Clean: e9_full vs E1 clip_vit_l14          | 0.99452 | 0.99165 |     0.00287 |        0.00211 |         0.00364 | 0.000999 |           458 |           253 |    0        |
| Clean: e9_full vs E5 dual_branch_distaug   | 0.99452 | 0.995   |    -0.00048 |       -0.00131 |         0.00028 | 0.232767 |           434 |           431 |    0.945789 |
| E4 noise_s0.05: e9_full vs E2 dual_branch  | 0.97557 | 0.46761 |     0.50795 |        0.4987  |         0.51834 | 0.000999 |         11755 |           471 |    0        |
| E4 noise_s0.05: e9_full vs E1 clip_vit_l14 | 0.97557 | 0.92488 |     0.05069 |        0.04752 |         0.05369 | 0.000999 |          2540 |           345 |    0        |
| E4 jpeg_q30: e9_full vs E2 dual_branch     | 0.97001 | 0.90158 |     0.06843 |        0.06377 |         0.07323 | 0.000999 |          2654 |          1288 |    0        |
| E4 blur_s2.0: e9_full vs E2 dual_branch    | 0.97561 | 0.89257 |     0.08305 |        0.07831 |         0.08823 | 0.000999 |         11665 |           431 |    0        |
| E4 resize_0.25: e9_full vs E2 dual_branch  | 0.97333 | 0.85982 |     0.11351 |        0.10745 |         0.11974 | 0.000999 |          9345 |           196 |    0        |
| E6 Kaggle 140k: e9_b vs E1 clip_vit_l14    | 0.78797 | 0.73382 |     0.05415 |        0.0501  |         0.0583  | 0.000999 |          1770 |          2934 |    0        |
| E6 Kaggle 140k: e9_b vs E2 dual_branch     | 0.78797 | 0.38892 |     0.39905 |        0.39071 |         0.40813 | 0.000999 |          2843 |           402 |    0        |
| E6 Kaggle 140k: e9_b vs e9_a               | 0.78797 | 0.75519 |     0.03278 |        0.02922 |         0.03616 | 0.000999 |           587 |           871 |    0        |
| E6 OpenFake: e9_full vs E2 dual_branch     | 0.54695 | 0.45603 |     0.09093 |        0.06595 |         0.11595 | 0.000999 |           415 |           321 |    0.000599 |
| E6 OpenFake: e9_full vs e9_b (Debiasing)   | 0.54695 | 0.4871  |     0.05985 |        0.04361 |         0.075   | 0.000999 |           313 |           106 |    0        |

### 7b. E3 Strict 3-Fold LOGO (Unseen-Generator Generalization)

| comparison                             |   auc_a |   auc_b |   delta_auc |   delta_ci_low |   delta_ci_high |   boot_p |   mcnemar_n10 |   mcnemar_n01 |   mcnemar_p |
|:---------------------------------------|--------:|--------:|------------:|---------------:|----------------:|---------:|--------------:|--------------:|------------:|
| inpainting: e9_b vs efficientnet_b0    | 0.99857 | 0.97069 |     0.02788 |        0.02504 |         0.03088 | 0.000999 |           918 |           115 |    0        |
| inpainting: e9_b vs dual_branch        | 0.99857 | 0.98646 |     0.01211 |        0.01049 |         0.01388 | 0.000999 |           635 |           121 |    0        |
| inpainting: e9_b vs clip_vit_l14       | 0.99857 | 0.99623 |     0.00235 |        0.00182 |         0.00299 | 0.000999 |           202 |            74 |    0        |
| inpainting: e9_full vs efficientnet_b0 | 0.9951  | 0.97069 |     0.02441 |        0.02163 |         0.02731 | 0.000999 |           852 |           203 |    0        |
| inpainting: e9_full vs dual_branch     | 0.9951  | 0.98646 |     0.00864 |        0.00699 |         0.01041 | 0.000999 |           576 |           216 |    0        |
| inpainting: e9_full vs clip_vit_l14    | 0.9951  | 0.99623 |    -0.00113 |       -0.00188 |        -0.00033 | 0.003996 |           174 |           200 |    0.196042 |
| insight: e9_b vs efficientnet_b0       | 0.97908 | 0.84696 |     0.13212 |        0.12461 |         0.13995 | 0.000999 |          2698 |           257 |    0        |
| insight: e9_b vs dual_branch           | 0.97908 | 0.87727 |     0.10181 |        0.09466 |         0.10849 | 0.000999 |          2707 |           244 |    0        |
| insight: e9_b vs clip_vit_l14          | 0.97908 | 0.96571 |     0.01337 |        0.01107 |         0.0161  | 0.000999 |           318 |           186 |    0        |
| insight: e9_full vs efficientnet_b0    | 0.96679 | 0.84696 |     0.11983 |        0.11195 |         0.12753 | 0.000999 |          2639 |           288 |    0        |
| insight: e9_full vs dual_branch        | 0.96679 | 0.87727 |     0.08951 |        0.08243 |         0.09631 | 0.000999 |          2662 |           289 |    0        |
| insight: e9_full vs clip_vit_l14       | 0.96679 | 0.96571 |     0.00108 |       -0.00103 |         0.00326 | 0.308691 |           267 |           225 |    0.064432 |
| text2img: e9_b vs efficientnet_b0      | 0.98634 | 0.95345 |     0.03289 |        0.02923 |         0.03648 | 0.000999 |          1074 |           525 |    0        |
| text2img: e9_b vs dual_branch          | 0.98634 | 0.97693 |     0.00941 |        0.00645 |         0.01209 | 0.000999 |           746 |           630 |    0.001923 |
| text2img: e9_b vs clip_vit_l14         | 0.98634 | 0.95293 |     0.03342 |        0.0306  |         0.03645 | 0.000999 |           854 |           150 |    0        |
| text2img: e9_full vs efficientnet_b0   | 0.96749 | 0.95345 |     0.01404 |        0.00978 |         0.0179  | 0.000999 |           946 |           668 |    0        |
| text2img: e9_full vs dual_branch       | 0.96749 | 0.97693 |    -0.00944 |       -0.01292 |        -0.0061  | 0.000999 |           616 |           771 |    3.5e-05  |
| text2img: e9_full vs clip_vit_l14      | 0.96749 | 0.95293 |     0.01456 |        0.0118  |         0.01745 | 0.000999 |           689 |           256 |    0        |

## 8. E8 Explainability (Grad-CAM & Mean YCbCr 2D DCT Spectra) + Live Gradio Verification

* **Chroma Fingerprint Discovery:** Mean 2D log-magnitude YCbCr DCT spectra (500 test images/class) reveal opposite luminance (`Y`) signatures across generators (smoothing in `insight` vs. high-frequency excess in `text2img`) alongside a **consistent `+1.0` log-magnitude chroma (`Cb/Cr`) energy surge across all 3 fake generators**, directly explaining why YCbCr DCT (`E9-b`) outperforms grayscale DCT (`E9-a`).
* **Live Gradio Demo (`app.py`):** Verified end-to-end on real (`wiki`) and fake (`inpainting`, `text2img`) test images (`8/8` accurate calibrated verdicts saved in `outputs/deepfake_project/eda/e8_gradio_test_log.json`).

![E8 Grad-CAM Visual Explanations](figures/e8_gradcam_overlays.png)

![E8 Mean YCbCr DCT Spectra](figures/e8_mean_dct_spectra_ycbcr.png)

## 9. Honest E9 Hypothesis Outcomes (Section 7.5 Falsifiable Claims)

| Claim | Outcome | Evidence |
| :--- | :--- | :--- |
| YCbCr chroma DCT + gate improves over grayscale static fusion | **Supported (small)** | `e9_b` vs `e9_a` clean ΔAUC `+0.00032` (p = 0.032); Kaggle 140k ΔAUC `+0.0328` (p = 0.001) |
| E9 improves unseen-generator generalization (E3) | **Supported** | `e9_b` ranks #1 on all 3 LOGO folds, significant vs. EffNet-B0, Dual-Branch & CLIP (p = 0.001) |
| Gate α(x) adaptively shifts weight to CLIP under distortion | **Not supported** | α(x) does not collapse, but it is nearly constant: `e9_full` stays at 0.235–0.257 across all 13 distortions; `e9_b` moves the *opposite* way (0.30 → 0.38 under noise/blur, i.e. more DCT weight) |
| Distortion robustness | **Partially supported** | `e9_full` ≥ 0.970 AUC on 13/13 distortions and significantly beats clean-trained E2/CLIP, but the equally augmented E5 Dual-Branch beats `e9_full` on 12/13 distortions (`e9_full` only wins `resize_0.25`) |
| Forensic Debiasing lowers Real-vs-Real FPR (E6) | **Not supported (falsified)** | `e9_full` FPR is higher than `e9_b` on Kaggle FFHQ reals (11.49% vs 1.71%) and OpenFake reals (42.7% vs 37.4%); debiasing raises OpenFake AUC (0.547 vs 0.487) but lowers Kaggle AUC (0.650 vs 0.788) |
| One variant improves all three axes simultaneously | **Not supported** | `e9_b` is best for in-domain, LOGO & Kaggle; `e9_full` is best for distortion robustness among E9 variants; no single model wins everything |

## 10. Limitations, Caveats & Protocol Deviations

* **E3 seeds (deviation from Track A):** Track A specifies 3 seeds for EffNet-B0 & Dual-Branch in E3. All E3 LOGO runs here use **1 seed (`42`)** and are reported as *indicative* with 1,000-sample bootstrap 95% CIs. In-domain seed variance for these architectures was small (`±0.0001–0.0003` AUC), but per-fold seed variance under LOGO was not measured.
* **Single-seed runs:** E1 ResNet-50, E1 CLIP, E5, E7, `e9_a`, all E4/E6 evaluations of E9, and all E3 runs are single-seed (*indicative/exploratory*).
* **CLIP augmentation asymmetry:** The frozen CLIP probe (E1/E3) and `e9_a`/`e9_b` use cached embeddings of un-augmented images, while CNNs see flip + color-jitter.
* **Grayscale DCT:** The E2 Dual-Branch DCT stream uses luminance only and discards Cb/Cr (deliberate simplification; E9 adds chroma).
* **`text2img` is not pixel-aligned:** `text2img` fakes are prompt-generated, not edits of the paired real face, so no real/fake pixel-pair claims are made.
* **Compression & resize history:** Lossless PNG does not remove pre-existing JPEG history in `wiki` reals or interpolation traces from resizing variable-size reals vs. fixed 512×512 fakes (the E0 shortcut). Kaggle 140k images are pre-compressed 256-px JPEGs, so E6 is a genuine out-of-domain shift.
* **OpenFake selection bias:** Face filtering discarded 94.88% of reals vs. 32.43% of fakes; the 2k slice is not representative of OpenFake as a whole.
* **Open-world limit:** All models stay near chance on OpenFake (best AUC 0.579, CLIP), so none should be trusted on modern 2024–2026 commercial generators without retraining.
* **Optional ablation not run:** The optional native-resolution (no-resize) center-crop ablation from Step 3 was skipped.
* **Persistence:** Artifacts were synced to the local workspace (`outputs/deepfake_project/`) after every run instead of Google Drive; one shared `configs/track_a.yaml` was used rather than per-experiment config files.
