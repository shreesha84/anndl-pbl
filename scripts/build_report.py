"""Re-runnable Publication Report, Master Tables & Combined Robustness Figure Builder (Zero GPU).

Reads `outputs/deepfake_project/metrics.csv` and `outputs/deepfake_project/eda/*` and outputs
a clean, Git-trackable `results/` directory containing:
  * `results/figures/combined_e4_e5_e9_robustness.png` (+ copies of verified EDA/E4/E9/E8 figures)
  * `results/tables/table1_e0_shortcuts.csv` ... `table7_e9_significance_tests.csv`
  * `results/results_summary.md` (publication-ready Markdown report with all tables & findings)

Safe to re-run at any time after new seeds (E9 s43/s44) or E3 LOGO folds complete.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs" / "deepfake_project"
EDA_DIR = OUT_DIR / "eda"
RES_DIR = REPO_ROOT / "results"
FIG_DIR = RES_DIR / "figures"
TAB_DIR = RES_DIR / "tables"


def _fmt_mean_std(vals: pd.Series, pct: bool = False) -> str:
    arr = vals.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return "—"
    scale = 100.0 if pct else 1.0
    suffix = "%" if pct else ""
    if len(arr) == 1:
        return f"{arr[0] * scale:.2f}{suffix}" if pct else f"{arr[0]:.4f}"
    m, s = float(np.mean(arr) * scale), float(np.std(arr, ddof=1) * scale)
    return f"{m:.2f} ± {s:.2f}{suffix}" if pct else f"{m:.4f} ± {s:.4f}"


def build_combined_robustness_plot(
    e4_df: pd.DataFrame, e5_df: pd.DataFrame, e9_df: pd.DataFrame, save_paths: List[Path]
) -> pd.DataFrame:
    """Plot 1x4 combined robustness curves comparing E1, E2, E5, and E9 across all 4 distortion families."""
    # Aggregate E4 by (model, distortion_family, distortion_name, distortion_param)
    e4_agg = (
        e4_df.groupby(["model", "distortion_family", "distortion_name", "distortion_param"], as_index=False)["roc_auc"]
        .mean()
    )
    e5_agg = (
        e5_df.groupby(["model", "distortion_family", "distortion_name", "distortion_param"], as_index=False)["roc_auc"]
        .mean()
    )
    e9_agg = (
        e9_df.groupby(["model", "distortion_family", "distortion_name", "distortion_param"], as_index=False)["roc_auc"]
        .mean()
    )
    comb = pd.concat([e4_agg, e5_agg, e9_agg], ignore_index=True)

    series_spec = [
        ("efficientnet_b0", "E1 EfficientNet-B0 (clean, 3s)", "#7F7F7F", "--", "o", 1.8),
        ("clip_vit_l14", "E1 Frozen CLIP ViT-L/14", "#636EFA", "-.", "^", 2.0),
        ("dual_branch", "E2 Dual-Branch DCT (clean, 3s)", "#EF553B", "--", "s", 2.0),
        ("dual_branch_distaug", "E5 Dual-Branch (distaug)", "#FFA15A", "-", "D", 2.2),
        ("e9_b", "E9-b (CLIP+YCbCr DCT+Gate)", "#AB63FA", ":", "v", 2.0),
        ("e9_full", "E9-full (+Forensic Debiasing)", "#00CC96", "-", "P", 2.8),
    ]

    families = [
        ("jpeg", "JPEG Quality (higher = cleaner)", True),
        ("resize", "Down-Up Scale (higher = cleaner)", True),
        ("blur", "Gaussian Blur Sigma", False),
        ("noise", "Gaussian Noise Std", False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8), sharey=True)
    for col, (fam, xlabel, invert_x) in enumerate(families):
        ax = axes[col]
        sub_f = comb[comb["distortion_family"] == fam]
        for model_key, label, color, ls, marker, lw in series_spec:
            sub_m = sub_f[sub_f["model"] == model_key].sort_values("distortion_param")
            if sub_m.empty:
                continue
            ax.plot(
                sub_m["distortion_param"].to_numpy(dtype=float),
                sub_m["roc_auc"].to_numpy(dtype=float),
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=lw,
                markersize=6.5,
            )
        if invert_x:
            ax.invert_xaxis()
        ax.set_title(fam.upper(), fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylim(0.42, 1.01)
        ax.grid(True, alpha=0.3)
        if col == 0:
            ax.set_ylabel("ROC-AUC (18k DFF Test)", fontsize=11, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.suptitle(
        "Master Distortion Robustness Comparison: Clean Baselines (E1/E2) vs Distortion-Aug (E5) vs Spectrum-Gated Hybrid (E9)",
        fontsize=12.5,
        fontweight="bold",
        y=1.12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for sp in save_paths:
        sp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(sp, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Wide pivot table for CSV/Markdown
    order_models = [s[0] for s in series_spec]
    piv = comb.pivot(index="distortion_name", columns="model", values="roc_auc")
    cols = [c for c in order_models if c in piv.columns]
    dist_order = [
        "jpeg_q90", "jpeg_q70", "jpeg_q50", "jpeg_q30",
        "resize_0.75", "resize_0.50", "resize_0.25",
        "blur_s0.5", "blur_s1.0", "blur_s2.0",
        "noise_s0.01", "noise_s0.03", "noise_s0.05",
    ]
    rows = [d for d in dist_order if d in piv.index]
    return piv.loc[rows, cols].round(4).reset_index()


def build_tables_and_report() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(OUT_DIR / "metrics.csv")
    # Deduplicate keeping last entry per (exp_id, model, seed, split)
    metrics_df = metrics_df.drop_duplicates(subset=["exp_id", "model", "seed", "split"], keep="last").reset_index(drop=True)

    # --- Copy verified figures ---
    for fig_name in [
        "e0_forensic_distributions.png",
        "e4_robustness_curves.png",
        "e9_gate_alpha_vs_distortion.png",
        "e8_gradcam_overlays.png",
        "e8_mean_dct_spectra_ycbcr.png",
    ]:
        src = EDA_DIR / fig_name
        if src.is_file():
            shutil.copy2(src, FIG_DIR / fig_name)

    # --- Table 1: E0 Forensic Shortcuts ---
    t1_rows = []
    e0 = metrics_df[metrics_df["exp_id"] == "E0"]
    for _, r in e0.iterrows():
        acc_val = r.get("acc_val_thresh")
        acc_str = f"{acc_val * 100:.2f}%" if pd.notna(acc_val) else "—"
        t1_rows.append(
            {
                "Model": r["model"],
                "Seed": int(r["seed"]),
                "ROC-AUC": f"{r['roc_auc']:.4f}",
                "95% CI": f"[{r['auc_ci_low']:.4f}, {r['auc_ci_high']:.4f}]",
                "EER": f"{r['eer'] * 100:.2f}%",
                "Acc@tau_val": acc_str,
            }
        )
    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(TAB_DIR / "table1_e0_shortcuts.csv", index=False)

    # --- Table 2: In-Domain Clean Test (E1, E2, E5, E9) ---
    in_dom = metrics_df[(metrics_df["exp_id"].isin(["E1", "E2", "E5", "E9"])) & (metrics_df["split"] == "test")]
    order_t2 = [
        ("E1", "clip_vit_l14"),
        ("E1", "efficientnet_b0"),
        ("E1", "resnet50"),
        ("E2", "dual_branch"),
        ("E5", "efficientnet_b0_distaug"),
        ("E5", "dual_branch_distaug"),
        ("E9", "e9_a"),
        ("E9", "e9_b"),
        ("E9", "e9_full"),
    ]
    t2_rows = []
    for exp_id, model in order_t2:
        sub = in_dom[(in_dom["exp_id"] == exp_id) & (in_dom["model"] == model)]
        if sub.empty:
            continue
        n_seeds = len(sub)
        seeds_str = f"{n_seeds} seeds" if n_seeds > 1 else f"1s (indicative)"
        ci_str = (
            f"[{sub['auc_ci_low'].iloc[0]:.4f}, {sub['auc_ci_high'].iloc[0]:.4f}]"
            if n_seeds == 1
            else f"min {sub['auc_ci_low'].min():.4f} / max {sub['auc_ci_high'].max():.4f}"
        )
        t2_rows.append(
            {
                "Exp": exp_id,
                "Model": model,
                "Seeds": seeds_str,
                "ROC-AUC": _fmt_mean_std(sub["roc_auc"]),
                "95% CI": ci_str,
                "EER": _fmt_mean_std(sub["eer"], pct=True),
                "Acc@tau_val": _fmt_mean_std(sub["acc_val_thresh"], pct=True),
                "Gate alpha": _fmt_mean_std(sub["alpha_mean"]) if "alpha_mean" in sub.columns and sub["alpha_mean"].notna().any() else "—",
            }
        )
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(TAB_DIR / "table2_in_domain_summary.csv", index=False)

    # --- Table 3 & Combined Plot: E4 + E5 + E9 ---
    e4_df = pd.read_csv(EDA_DIR / "e4_distortion_results.csv")
    e5_df = pd.read_csv(EDA_DIR / "e5_distortion_results.csv")
    e9_e4_df = pd.read_csv(EDA_DIR / "e9_distortion_results.csv")
    t3 = build_combined_robustness_plot(
        e4_df,
        e5_df,
        e9_e4_df,
        save_paths=[FIG_DIR / "combined_e4_e5_e9_robustness.png", EDA_DIR / "combined_e4_e5_e9_robustness.png"],
    )
    t3.to_csv(TAB_DIR / "table3_e4_e5_e9_distortions.csv", index=False)

    # --- Table 4: E6 Cross-Dataset + Real-vs-Real FPR ---
    e6_base = pd.read_csv(EDA_DIR / "e6_cross_dataset_results.csv")
    e6_e9 = pd.read_csv(EDA_DIR / "e9_cross_dataset_results.csv")
    e6_all = pd.concat([e6_base, e6_e9], ignore_index=True)
    t4_rows = []
    for ds_name in ["kaggle_140k", "openfake_core_test"]:
        sub_ds = e6_all[e6_all["split"] == ds_name]
        for model in ["efficientnet_b0", "resnet50", "dual_branch", "clip_vit_l14", "e9_a", "e9_b", "e9_full"]:
            sub_m = sub_ds[sub_ds["model"] == model]
            if sub_m.empty:
                continue
            t4_rows.append(
                {
                    "Dataset": ds_name,
                    "Model": model,
                    "Seeds": f"{len(sub_m)}s" if len(sub_m) > 1 else "1s (indic.)",
                    "ROC-AUC": _fmt_mean_std(sub_m["roc_auc"]),
                    "EER": _fmt_mean_std(sub_m["eer"], pct=True),
                    "Real-vs-Real FPR@tau_val": _fmt_mean_std(sub_m["real_vs_real_fpr_at_tau_val"], pct=True),
                }
            )
    t4 = pd.DataFrame(t4_rows)
    t4.to_csv(TAB_DIR / "table4_e6_cross_dataset.csv", index=False)

    # --- Table 5: E7 Architectural Ablations ---
    e7 = metrics_df[metrics_df["exp_id"] == "E7"]
    t5_rows = []
    for model in ["freq_only", "spatial_only", "fusion_no_aux", "fusion_with_aux"]:
        sub = e7[e7["model"] == model]
        if sub.empty:
            continue
        r = sub.iloc[0]
        t5_rows.append(
            {
                "Ablation Variant": model,
                "ROC-AUC": f"{r['roc_auc']:.4f}",
                "95% CI": f"[{r['auc_ci_low']:.4f}, {r['auc_ci_high']:.4f}]",
                "EER": f"{r['eer'] * 100:.2f}%",
                "Acc@tau_val": f"{r['acc_val_thresh'] * 100:.2f}%",
            }
        )
    t5 = pd.DataFrame(t5_rows)
    t5.to_csv(TAB_DIR / "table5_e7_ablations.csv", index=False)

    # --- Table 6: E3 Strict 3-Fold LOGO (Per-Fold, NEVER Averaged!) ---
    e3 = metrics_df[metrics_df["exp_id"].astype(str).str.startswith("E3_LOGO_")]
    t6_rows = []
    for fold in ["inpainting", "insight", "text2img"]:
        sub_f = e3[e3["exp_id"] == f"E3_LOGO_{fold}"]
        for model in sub_f["model"].unique():
            sub_m = sub_f[sub_f["model"] == model]
            t6_rows.append(
                {
                    "Held-Out Generator": fold,
                    "Model": model,
                    "Seeds": f"{len(sub_m)}s" if len(sub_m) > 1 else "1s (indic.)",
                    "ROC-AUC": _fmt_mean_std(sub_m["roc_auc"]),
                    "EER": _fmt_mean_std(sub_m["eer"], pct=True),
                    "Acc@tau_val": _fmt_mean_std(sub_m["acc_val_thresh"], pct=True),
                    "Acc@tau_oracle": _fmt_mean_std(sub_m["acc_oracle"], pct=True),
                }
            )
    t6 = pd.DataFrame(t6_rows)
    t6.to_csv(TAB_DIR / "table6_e3_logo_per_fold.csv", index=False)

    # --- Table 7: Paired Bootstrap & McNemar Significance Tests (E9 Clean/E4/E6) ---
    t7 = pd.read_csv(EDA_DIR / "e9_significance_tests.csv")
    t7.to_csv(TAB_DIR / "table7_e9_significance_tests.csv", index=False)

    # --- Table 8: E3 LOGO Paired Significance Tests (if generated) ---
    e3_sig_path = EDA_DIR / "e3_significance_tests.csv"
    t8 = pd.read_csv(e3_sig_path) if e3_sig_path.is_file() else pd.DataFrame()
    if not t8.empty:
        t8.to_csv(TAB_DIR / "table8_e3_significance_tests.csv", index=False)

    # --- OpenFake Discard Log ---
    discard_log = json.loads((EDA_DIR / "e6_openfake_discard_log.json").read_text(encoding="utf-8"))

    # --- Render Publication-Ready Markdown Report ---
    def _md(df: pd.DataFrame) -> str:
        return df.to_markdown(index=False) if not df.empty else "_No rows yet._"

    md_lines = [
        "# Deepfake Image Detection — Track A Empirical Results Summary",
        "",
        "> Auto-generated from `outputs/deepfake_project/metrics.csv` and `outputs/deepfake_project/eda/*` via `scripts/build_report.py`.",
        "",
        "## 1. E0 Forensic Metadata Shortcut Discovery",
        "",
        "Raw `OpenRL/DeepFakeFace` metadata alone separates real (`wiki`) vs fake (`inpainting`, `insight`, `text2img`) with **1.0000 ROC-AUC** (`LightGBM`) because all 90,000 fakes are fixed `512×512` RGB JPEGs while web `wiki` reals vary in resolution and **9.5% (`2,840 / 30,000`) are grayscale (`L`) vs. 0% of fakes**.",
        "",
        _md(t1),
        "",
        "![E0 Forensic Distributions](figures/e0_forensic_distributions.png)",
        "",
        "## 2. E1, E2, E5 & E9 In-Domain Clean Test Performance (18,000 DFF Test Images)",
        "",
        _md(t2),
        "",
        "## 3. E4, E5 & E9 Fixed 13-Condition Distortion Robustness (ROC-AUC)",
        "",
        "Static 2D DCT (`E2 dual_branch`) collapses to random chance under `noise_s0.05` (`0.5049`) while Frozen CLIP holds at `0.9249`. Our Spectrum-Gated Hybrid with Forensic Debiasing (`E9-full`) maintains **≥ 0.9700 ROC-AUC across all 13/13 distortions**.",
        "",
        _md(t3),
        "",
        "![Combined E4 E5 E9 Robustness](figures/combined_e4_e5_e9_robustness.png)",
        "",
        "![E9 Gate Alpha vs Distortion](figures/e9_gate_alpha_vs_distortion.png)",
        "",
        "## 4. E6 Zero-Shot Cross-Dataset Generalization & Real-vs-Real FPR",
        "",
        f"* **OpenFake Asymmetric Face-Detection Discard Bias:** `{discard_log['real_0']['discard_rate']*100:.2f}%` of reals discarded (`{discard_log['real_0']['discarded_no_face']:,}/{discard_log['real_0']['seen']:,}`) vs. `{discard_log['fake_1']['discard_rate']*100:.2f}%` of fakes discarded (`{discard_log['fake_1']['discarded_no_face']:,}/{discard_log['fake_1']['seen']:,}`).",
        "",
        _md(t4),
        "",
        "## 5. E7 Architectural Ablation Study (50k Zero-Leakage Subset)",
        "",
        _md(t5),
        "",
        "## 6. E3 Strict 3-Fold Leave-One-Generator-Out (Per-Fold, Never Averaged)",
        "",
        _md(t6),
        "",
        "## 7. Paired Bootstrap (1,000 Resamples) & Exact McNemar Significance Tests",
        "",
        "### 7a. In-Domain Clean, E4 Distortions & E6 Cross-Dataset",
        "",
        _md(t7),
        "",
        "### 7b. E3 Strict 3-Fold LOGO (Unseen-Generator Generalization)",
        "",
        _md(t8),
        "",
        "## 8. E8 Explainability (Grad-CAM & Mean YCbCr 2D DCT Spectra) + Live Gradio Verification",
        "",
        "* **Chroma Fingerprint Discovery:** Mean 2D log-magnitude YCbCr DCT spectra (500 test images/class) reveal opposite luminance (`Y`) signatures across generators (smoothing in `insight` vs. high-frequency excess in `text2img`) alongside a **consistent `+1.0` log-magnitude chroma (`Cb/Cr`) energy surge across all 3 fake generators**, directly explaining why YCbCr DCT (`E9-b`) outperforms grayscale DCT (`E9-a`).",
        "* **Live Gradio Demo (`app.py`):** Verified end-to-end on real (`wiki`) and fake (`inpainting`, `text2img`) test images (`8/8` accurate calibrated verdicts saved in `outputs/deepfake_project/eda/e8_gradio_test_log.json`).",
        "",
        "![E8 Grad-CAM Visual Explanations](figures/e8_gradcam_overlays.png)",
        "",
        "![E8 Mean YCbCr DCT Spectra](figures/e8_mean_dct_spectra_ycbcr.png)",
        "",
        "## 9. Honest E9 Hypothesis Outcomes (Section 7.5 Falsifiable Claims)",
        "",
        "| Claim | Outcome | Evidence |",
        "| :--- | :--- | :--- |",
        "| YCbCr chroma DCT + gate improves over grayscale static fusion | **Supported (small)** | `e9_b` vs `e9_a` clean ΔAUC `+0.00032` (p = 0.032); Kaggle 140k ΔAUC `+0.0328` (p = 0.001) |",
        "| E9 improves unseen-generator generalization (E3) | **Supported** | `e9_b` ranks #1 on all 3 LOGO folds, significant vs. EffNet-B0, Dual-Branch & CLIP (p = 0.001) |",
        "| Gate α(x) adaptively shifts weight to CLIP under distortion | **Not supported** | α(x) does not collapse, but it is nearly constant: `e9_full` stays at 0.235–0.257 across all 13 distortions; `e9_b` moves the *opposite* way (0.30 → 0.38 under noise/blur, i.e. more DCT weight) |",
        "| Distortion robustness | **Partially supported** | `e9_full` ≥ 0.970 AUC on 13/13 distortions and significantly beats clean-trained E2/CLIP, but the equally augmented E5 Dual-Branch beats `e9_full` on 12/13 distortions (`e9_full` only wins `resize_0.25`) |",
        "| Forensic Debiasing lowers Real-vs-Real FPR (E6) | **Not supported (falsified)** | `e9_full` FPR is higher than `e9_b` on Kaggle FFHQ reals (11.49% vs 1.71%) and OpenFake reals (42.7% vs 37.4%); debiasing raises OpenFake AUC (0.547 vs 0.487) but lowers Kaggle AUC (0.650 vs 0.788) |",
        "| One variant improves all three axes simultaneously | **Not supported** | `e9_b` is best for in-domain, LOGO & Kaggle; `e9_full` is best for distortion robustness among E9 variants; no single model wins everything |",
        "",
        "## 10. Limitations, Caveats & Protocol Deviations",
        "",
        "* **E3 seeds (deviation from Track A):** Track A specifies 3 seeds for EffNet-B0 & Dual-Branch in E3. All E3 LOGO runs here use **1 seed (`42`)** and are reported as *indicative* with 1,000-sample bootstrap 95% CIs. In-domain seed variance for these architectures was small (`±0.0001–0.0003` AUC), but per-fold seed variance under LOGO was not measured.",
        "* **Single-seed runs:** E1 ResNet-50, E1 CLIP, E5, E7, `e9_a`, all E4/E6 evaluations of E9, and all E3 runs are single-seed (*indicative/exploratory*).",
        "* **CLIP augmentation asymmetry:** The frozen CLIP probe (E1/E3) and `e9_a`/`e9_b` use cached embeddings of un-augmented images, while CNNs see flip + color-jitter.",
        "* **Grayscale DCT:** The E2 Dual-Branch DCT stream uses luminance only and discards Cb/Cr (deliberate simplification; E9 adds chroma).",
        "* **`text2img` is not pixel-aligned:** `text2img` fakes are prompt-generated, not edits of the paired real face, so no real/fake pixel-pair claims are made.",
        "* **Compression & resize history:** Lossless PNG does not remove pre-existing JPEG history in `wiki` reals or interpolation traces from resizing variable-size reals vs. fixed 512×512 fakes (the E0 shortcut). Kaggle 140k images are pre-compressed 256-px JPEGs, so E6 is a genuine out-of-domain shift.",
        "* **OpenFake selection bias:** Face filtering discarded 94.88% of reals vs. 32.43% of fakes; the 2k slice is not representative of OpenFake as a whole.",
        "* **Open-world limit:** All models stay near chance on OpenFake (best AUC 0.579, CLIP), so none should be trusted on modern 2024–2026 commercial generators without retraining.",
        "* **Optional ablation not run:** The optional native-resolution (no-resize) center-crop ablation from Step 3 was skipped.",
        "* **Persistence:** Artifacts were synced to the local workspace (`outputs/deepfake_project/`) after every run instead of Google Drive; one shared `configs/track_a.yaml` was used rather than per-experiment config files.",
        "",
    ]

    (RES_DIR / "results_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Report & figures generated cleanly in {RES_DIR}", flush=True)


if __name__ == "__main__":
    build_tables_and_report()
