"""E8 Explainability, Spectral Analysis & End-to-End Gradio Inference Verification.

Generates:
  1. `eda/e8_gradcam_overlays.png` — Grad-CAM heatmaps on the `(B, 1280, 7, 7)` EfficientNet-B0
     spatial feature map for `E1_efficientnet_b0_42` vs `E2_dual_branch_42` across real & fake generators.
  2. `eda/e8_mean_dct_spectra_ycbcr.png` — Mean 2D log-magnitude DCT spectra (Y, Cb, Cr) for `wiki` reals
     and per-generator difference maps (`fake - real`) across 2,000 test images (500/class).
  3. `eda/e8_gradio_test_log.json` — Automated end-to-end verification of `app.predict_image` on
     real and fake test images (checking off the final item in Section 8).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor
from src.models.dual_branch import _make_ortho_dct_matrix
from src.models.spectrum_gated_hybrid import rgb01_to_ycbcr01
from src.train.engine import build_model_and_mode


def _resolve_path(row: pd.Series, png_root: Path) -> Path:
    if "rel_png_path" in row.index and pd.notna(row["rel_png_path"]):
        p = png_root / str(row["rel_png_path"])
        if p.is_file():
            return p
    return Path(str(row["path"]))


def _compute_gradcam(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    rgb_t: torch.Tensor,
    gray_t: torch.Tensor | None,
    mode: str,
) -> Tuple[np.ndarray, float]:
    """Compute Grad-CAM heatmap `(224, 224)` in [0, 1] and P(Fake) from the `(B, 1280, 7, 7)` conv layer."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_m: Any, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_m: Any, _gin: Any, gout: Tuple[torch.Tensor, ...]) -> None:
        gradients.append(gout[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        out = model(rgb_t, gray_t) if mode == "dual" else model(rgb_t)
        logit = out["main"].squeeze()
        prob = float(torch.sigmoid(logit).item())
        logit.backward()

        act = activations[0]  # (1, 1280, 7, 7)
        grad = gradients[0]   # (1, 1280, 7, 7)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / max(float(cam_np.max() - cam_np.min()), 1e-8)
        return cam_np, prob
    finally:
        h1.remove()
        h2.remove()


def _overlay_heatmap(rgb_u8: np.ndarray, cam01: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat_bgr = cv2.applyColorMap((np.clip(cam01, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_u8.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def run_gradcam_figure(
    test_df: pd.DataFrame, ckpt_dir: Path, png_root: Path, save_path: Path, dev: torch.device
) -> None:
    """Generate 3x4 Grad-CAM comparison figure for EfficientNet-B0 vs Dual-Branch."""
    # Load E1 EfficientNet-B0 and E2 Dual-Branch
    eff_ckpt = torch.load(ckpt_dir / "E1_efficientnet_b0_42.pt", map_location=dev, weights_only=False)
    eff_model, _ = build_model_and_mode("efficientnet_b0", pretrained=False)
    eff_model.load_state_dict(eff_ckpt["model_state_dict"])
    eff_model = eff_model.to(dev).eval()

    dual_ckpt = torch.load(ckpt_dir / "E2_dual_branch_42.pt", map_location=dev, weights_only=False)
    dual_model, _ = build_model_and_mode("dual_branch", pretrained=False, use_aux=True)
    dual_model.load_state_dict(dual_ckpt["model_state_dict"])
    dual_model = dual_model.to(dev).eval()

    # Locate the (B, 1280, 7, 7) final conv layer in both models
    eff_target = eff_model.get_gradcam_target_layer()
    dual_target = dual_model.get_gradcam_target_layer()

    gens = ["wiki", "inpainting", "insight", "text2img"]
    titles = ["Real (wiki)", "Fake (inpainting)", "Fake (insight)", "Fake (text2img)"]

    fig, axes = plt.subplots(3, 4, figsize=(16, 11.5))
    for col, (g, title) in enumerate(zip(gens, titles)):
        row = test_df[test_df["generator"] == g].iloc[5]
        img_path = _resolve_path(row, png_root)
        rgb = np.asarray(Image.open(img_path).convert("RGB").resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        rgb_t = rgb_uint8_to_imagenet_tensor(rgb).unsqueeze(0).to(dev)
        gray_t = rgb_uint8_to_dct_gray_tensor(rgb).unsqueeze(0).to(dev)

        cam_eff, p_eff = _compute_gradcam(eff_model, eff_target, rgb_t, None, mode="spatial")
        cam_dual, p_dual = _compute_gradcam(dual_model, dual_target, rgb_t, gray_t, mode="dual")

        axes[0, col].imshow(rgb)
        axes[0, col].set_title(title, fontsize=12, fontweight="bold")
        axes[1, col].imshow(_overlay_heatmap(rgb, cam_eff))
        axes[1, col].set_title(f"EffNet-B0 | P(Fake)={p_eff:.3f}", fontsize=10)
        axes[2, col].imshow(_overlay_heatmap(rgb, cam_dual))
        axes[2, col].set_title(f"Dual-Branch | P(Fake)={p_dual:.3f}", fontsize=10)

        for r_idx in range(3):
            axes[r_idx, col].axis("off")

    axes[0, 0].set_ylabel("Input 224x224", fontsize=11, fontweight="bold")
    axes[1, 0].set_ylabel("E1 EffNet-B0\nGrad-CAM", fontsize=11, fontweight="bold")
    axes[2, 0].set_ylabel("E2 Dual-Branch\nGrad-CAM", fontsize=11, fontweight="bold")
    fig.suptitle(
        "E8 Grad-CAM Visual Explanations on (B, 1280, 7, 7) Spatial Conv Features",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[E8] Saved Grad-CAM overlays -> {save_path}", flush=True)


@torch.no_grad()
def run_mean_ycbcr_dct_spectra(
    test_df: pd.DataFrame, png_root: Path, save_path: Path, dev: torch.device, n_per_class: int = 500
) -> None:
    """Compute & plot mean 2D log-magnitude DCT spectra (Y, Cb, Cr) for wiki reals vs fake generators."""
    c_mat = _make_ortho_dct_matrix(224).to(dev)
    gens = ["wiki", "inpainting", "insight", "text2img"]
    mean_specs: Dict[str, np.ndarray] = {}

    for g in gens:
        sub = test_df[test_df["generator"] == g].head(n_per_class)
        acc = torch.zeros((3, 224, 224), dtype=torch.float64, device=dev)
        cnt = 0
        for _, r in sub.iterrows():
            rgb = np.asarray(Image.open(_resolve_path(r, png_root)).convert("RGB"), dtype=np.uint8)
            rgb01 = torch.from_numpy(np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(dev)
            ycbcr = rgb01_to_ycbcr01(rgb01)  # (1, 3, 224, 224)
            y_dct = torch.matmul(torch.matmul(c_mat, ycbcr), c_mat.t())
            log_mag = torch.log(torch.abs(y_dct) + 1e-6).squeeze(0).to(torch.float64)
            acc += log_mag
            cnt += 1
        mean_specs[g] = (acc / max(1, cnt)).cpu().numpy()
        print(f"[E8] Computed mean YCbCr 2D DCT spectrum for {g} ({cnt} images)", flush=True)

    ch_names = ["Y (Luminance)", "Cb (Blue Chroma)", "Cr (Red Chroma)"]
    fig, axes = plt.subplots(3, 4, figsize=(17, 11.5))

    for ch_idx, ch_label in enumerate(ch_names):
        real_spec = mean_specs["wiki"][ch_idx]
        # Col 0: Real mean log-magnitude spectrum
        im0 = axes[ch_idx, 0].imshow(real_spec, cmap="inferno")
        axes[ch_idx, 0].set_title(f"{ch_label}\nReal (wiki) Mean log|DCT|", fontsize=10, fontweight="bold")
        axes[ch_idx, 0].axis("off")
        fig.colorbar(im0, ax=axes[ch_idx, 0], fraction=0.046, pad=0.04)

        # Cols 1-3: Difference maps (Fake - Real) with shared symmetric colorbar
        diffs = [mean_specs[g][ch_idx] - real_spec for g in ["inpainting", "insight", "text2img"]]
        vmax = float(max(np.percentile(np.abs(d), 99) for d in diffs))
        vmax = max(vmax, 1e-4)
        for col_offset, (g, diff) in enumerate(zip(["inpainting", "insight", "text2img"], diffs), start=1):
            im = axes[ch_idx, col_offset].imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            axes[ch_idx, col_offset].set_title(f"{ch_label}\n{g} − Real (Δ log|DCT|)", fontsize=10, fontweight="bold")
            axes[ch_idx, col_offset].axis("off")
            fig.colorbar(im, ax=axes[ch_idx, col_offset], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"E8 Mean 2D Log-Magnitude YCbCr DCT Spectra & Generator Fingerprints ({n_per_class} Test Images/Class)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[E8] Saved mean YCbCr DCT spectra -> {save_path}", flush=True)


def run_gradio_live_test(
    test_df: pd.DataFrame, ckpt_dir: Path, png_root: Path, save_path: Path
) -> None:
    """Verify `app.predict_image` end-to-end on real & fake sample images (Section 8 checklist)."""
    import app

    # Point app.py checkpoint paths to current ckpt_dir
    for spec in app.MODEL_CHOICES.values():
        spec["ckpt"] = ckpt_dir / Path(spec["ckpt"]).name

    samples = [
        ("wiki", 0, test_df[test_df["generator"] == "wiki"].iloc[0]),
        ("wiki", 0, test_df[test_df["generator"] == "wiki"].iloc[1]),
        ("inpainting", 1, test_df[test_df["generator"] == "inpainting"].iloc[0]),
        ("text2img", 1, test_df[test_df["generator"] == "text2img"].iloc[0]),
    ]
    model_keys = [
        "E9-full (Spectrum-Gated CLIP + YCbCr DCT + Debiasing)",
        "E9-b (Spectrum-Gated CLIP + YCbCr DCT)",
    ]

    log_rows: List[Dict[str, Any]] = []
    for mkey in model_keys:
        for gen, true_label, row in samples:
            pil_img = Image.open(_resolve_path(row, png_root)).convert("RGB")
            scores, details_md, crop_im, dct_im = app.predict_image(pil_img, mkey)
            assert "FAKE (AI-Generated)" in scores and "REAL (Authentic Photo)" in scores
            assert crop_im is not None and crop_im.size == (224, 224)
            assert dct_im is not None and dct_im.size == (224, 224)
            p_fake = float(scores["FAKE (AI-Generated)"])
            log_rows.append(
                {
                    "model": mkey,
                    "generator": gen,
                    "true_label": true_label,
                    "prob_fake": round(p_fake, 6),
                    "verdict_line": details_md.splitlines()[0],
                }
            )
            print(f"[E8/Gradio] {mkey[:10]} | {gen:10s} (y={true_label}) -> P(Fake)={p_fake:.4f}", flush=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps({"status": "PASSED", "tests": log_rows}, indent=2), encoding="utf-8")
    print(f"[E8/Gradio] Live inference test PASSED ({len(log_rows)} samples) -> {save_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E8 Explainability & Gradio Verification")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--png-root", default="/content/dff_png")
    parser.add_argument("--n-spectra", type=int, default=500)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    eda_dir = out_dir / "eda"
    png_root = Path(args.png_root)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_df = pd.read_csv(args.metadata_csv)
    test_df = meta_df[meta_df["split"] == "test"].reset_index(drop=True)

    run_gradcam_figure(test_df, ckpt_dir, png_root, eda_dir / "e8_gradcam_overlays.png", dev)
    run_mean_ycbcr_dct_spectra(test_df, png_root, eda_dir / "e8_mean_dct_spectra_ycbcr.png", dev, n_per_class=args.n_spectra)
    run_gradio_live_test(test_df, ckpt_dir, png_root, eda_dir / "e8_gradio_test_log.json")


if __name__ == "__main__":
    main()
