"""Comprehensive unit tests for Steps 4 & 5 and Section 8 invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.fft
import torch
from PIL import Image

from src.config import load_config
from src.data.datasets import (
    DeepfakeImageDataset,
    build_albumentations_transform,
    compute_imbalance_controls,
    rgb_uint8_to_dct_gray_tensor,
    rgb_uint8_to_imagenet_tensor,
)
from src.models.baselines import build_efficientnet_b0, build_resnet50
from src.models.dual_branch import (
    DualBranchDCTDetector,
    FreqOnlyDCTDetector,
    _make_ortho_dct_matrix,
)
from src.train.engine import train_cnn_experiment


def test_branch_normalizations_strictly_isolated() -> None:
    """Verify ImageNet RGB vs un-normalized [0, 1] grayscale DCT separation."""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)

    t_rgb = rgb_uint8_to_imagenet_tensor(rgb)
    t_gray = rgb_uint8_to_dct_gray_tensor(rgb)

    assert t_rgb.shape == (3, 224, 224)
    assert t_gray.shape == (1, 224, 224)
    # ImageNet-normalized values span negative and positive (approx [-2.12, 2.64])
    assert float(t_rgb.min()) < -1.0 and float(t_rgb.max()) > 1.0
    # DCT grayscale input MUST be strictly in [0.0, 1.0] (never ImageNet-normalized)
    assert float(t_gray.min()) >= 0.0 and float(t_gray.max()) <= 1.0


def test_ortho_2d_dct_matches_scipy_exactly() -> None:
    """Verify our pure-PyTorch 2D DCT-II matrix equals scipy.fft.dctn(..., norm='ortho')."""
    rng = np.random.default_rng(42)
    x_np = rng.random((224, 224), dtype=np.float32)
    ref = scipy.fft.dctn(x_np, type=2, norm="ortho")

    c = _make_ortho_dct_matrix(224)
    x_t = torch.from_numpy(x_np)
    out = (c @ x_t @ c.t()).numpy()
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_single_imbalance_control_xor() -> None:
    """Verify strictly ONE imbalance correction is active (never both)."""
    labels = np.array([0] * 10 + [1] * 30)  # 1:3 real:fake ratio like DFF

    sampler_pw, pos_w = compute_imbalance_controls(labels, "pos_weight")
    assert sampler_pw is None and pos_w is not None
    assert np.isclose(float(pos_w.item()), 10.0 / 30.0, atol=1e-5)

    sampler_ws, pos_w_ws = compute_imbalance_controls(labels, "weighted_sampler")
    assert sampler_ws is not None and pos_w_ws is None


def test_model_architectures_shapes_and_param_count() -> None:
    """Verify exact shapes, Grad-CAM hook (B, 1280, 7, 7), and ~4.9M Dual-Branch params."""
    rgb = torch.randn(2, 3, 224, 224)
    gray = torch.rand(2, 1, 224, 224)

    # 1. Dual-Branch DCT CNN
    dual = DualBranchDCTDetector(pretrained=False, image_size=224, use_aux=True)
    n_params = sum(p.numel() for p in dual.parameters())
    # Plan spec: ~4.9M parameters (EffNet-B0 ~4.0M + DCT branch ~0.67M + Fusion ~0.40M)
    assert 4_500_000 <= n_params <= 5_500_000, f"Unexpected Dual-Branch param count: {n_params:,}"

    # Verify Grad-CAM target layer outputs (B, 1280, 7, 7)
    captured = {}

    def _hook(_mod, _inp, output):
        captured["shape"] = tuple(output.shape)

    h = dual.get_gradcam_target_layer().register_forward_hook(_hook)
    out = dual(rgb, gray)
    h.remove()
    assert captured["shape"] == (2, 1280, 7, 7)
    assert out["main"].shape == (2, 1)
    assert out["spatial"].shape == (2, 1)
    assert out["freq"].shape == (2, 1)

    # 2. Dual-Branch without aux (E7 ablation)
    dual_no_aux = DualBranchDCTDetector(pretrained=False, image_size=224, use_aux=False)
    out_na = dual_no_aux(rgb, gray)
    assert set(out_na.keys()) == {"main"}

    # 3. Freq-only (E7 ablation)
    freq_only = FreqOnlyDCTDetector(image_size=224)
    assert freq_only(gray)["main"].shape == (2, 1)

    # 4. Spatial baselines
    eff = build_efficientnet_b0(pretrained=False)
    res = build_resnet50(pretrained=False)
    assert eff(rgb)["main"].shape == (2, 1)
    assert res(rgb)["main"].shape == (2, 1)


def test_dual_branch_mini_training_loop_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end 1-epoch smoke test of train_cnn_experiment on synthetic PNGs."""
    drive = tmp_path / "drive"
    png_root = tmp_path / "png"
    monkeypatch.setenv("DRIVE_PROJECT_DIR", str(drive))
    cfg = load_config("configs/track_a.yaml")
    cfg["project"]["bootstrap_samples"] = 50

    rng = np.random.default_rng(123)
    rows = []
    for sp, n in [("train", 16), ("val", 8), ("test", 8)]:
        for i in range(n):
            lbl = 0 if i < n // 2 else 1
            gen = "wiki" if lbl == 0 else "inpainting"
            p = png_root / gen / f"{sp}_{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            arr = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
            Image.fromarray(arr).save(p, format="PNG")
            rows.append(
                {
                    "path": str(p),
                    "rel_png_path": f"{gen}/{sp}_{i}.png",
                    "label": lbl,
                    "generator": gen,
                    "source_id": f"{sp}_{i}",
                    "split": sp,
                }
            )
    df = pd.DataFrame(rows)
    res = train_cnn_experiment(
        train_df=df[df["split"] == "train"],
        val_df=df[df["split"] == "val"],
        test_df=df[df["split"] == "test"],
        cfg=cfg,
        exp_id="E2",
        arch="dual_branch",
        seed=42,
        epochs=1,
        batch_size=8,
        num_workers=0,
        pretrained=False,
        device="cpu",
    )
    assert Path(res["checkpoint_path"]).is_file()
    assert Path(res["preds_path"]).is_file()
    assert (drive / "metrics.csv").is_file()
    assert 0.0 <= res["metrics"]["roc_auc"] <= 1.0
    assert "tau_val" in res["metrics"] and "tau_oracle" in res["metrics"]
