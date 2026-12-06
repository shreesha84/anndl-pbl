"""Unit tests for E9 Spectrum-Gated CLIP + YCbCr DCT Hybrid and Statistical Significance Tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.stats_tests import mcnemar_test, paired_bootstrap_auc_test


def test_paired_bootstrap_and_mcnemar_significance() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 500 + [1] * 500)
    # Model A is clearly better than Model B
    probs_a = np.where(y == 1, rng.uniform(0.7, 0.99, size=1000), rng.uniform(0.01, 0.3, size=1000))
    probs_b = np.where(y == 1, rng.uniform(0.35, 0.75, size=1000), rng.uniform(0.25, 0.65, size=1000))

    boot = paired_bootstrap_auc_test(y, probs_a, probs_b, n_bootstrap=200, seed=42)
    assert boot["delta_auc"] > 0.05
    assert boot["p_value"] < 0.05

    mcn = mcnemar_test(y, probs_a, probs_b, tau_a=0.5, tau_b=0.5)
    assert mcn["n10_a_only"] > mcn["n01_b_only"]
    assert mcn["p_value"] < 0.05


def test_e9_variants_shapes_gate_and_param_count() -> None:
    torch = pytest.importorskip("torch")
    from src.models.spectrum_gated_hybrid import SpectrumGatedCLIPDCTHybrid, rgb01_to_ycbcr01

    rgb01 = torch.rand(4, 3, 224, 224)
    ycbcr = rgb01_to_ycbcr01(rgb01)
    assert ycbcr.shape == (4, 3, 224, 224)
    assert float(ycbcr.min()) >= 0.0 and float(ycbcr.max()) <= 1.0

    clip_emb = torch.randn(4, 768)
    clip_emb = clip_emb / clip_emb.norm(dim=-1, keepdim=True)

    for variant in ("e9_a", "e9_b", "e9_full"):
        model = SpectrumGatedCLIPDCTHybrid(variant=variant, image_size=224)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert 800_000 <= n_params <= 1_600_000, f"Unexpected trainable params for {variant}: {n_params:,}"
        out = model(clip_emb, rgb01)
        assert out["main"].shape == (4, 1)
        assert out["clip"].shape == (4, 1)
        assert out["freq"].shape == (4, 1)
        assert out["alpha"].shape == (4, 1)
        assert float(out["alpha"].min()) > 0.0 and float(out["alpha"].max()) < 1.0
