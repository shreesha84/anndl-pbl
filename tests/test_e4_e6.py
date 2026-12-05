"""Unit tests for E4 fixed distortion grid and E6 cross-dataset helpers."""

from __future__ import annotations

import numpy as np

from src.eval.cross_dataset import _parse_openfake_label
from src.eval.distortions import DISTORTION_GRID, apply_fixed_distortion


def test_distortion_grid_exact_13_conditions_and_determinism() -> None:
    assert len(DISTORTION_GRID) == 13
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)

    for family, name, param in DISTORTION_GRID:
        out1 = apply_fixed_distortion(img, family, param, sample_idx=17)
        out2 = apply_fixed_distortion(img, family, param, sample_idx=17)
        assert out1.shape == (224, 224, 3), f"Bad shape for {name}"
        assert out1.dtype == np.uint8, f"Bad dtype for {name}"
        np.testing.assert_array_equal(out1, out2, err_msg=f"Non-deterministic {name}")


def test_openfake_label_parser() -> None:
    assert _parse_openfake_label({"label": 0}) == 0
    assert _parse_openfake_label({"label": 1}) == 1
    assert _parse_openfake_label({"label": "real"}) == 0
    assert _parse_openfake_label({"label": "fake"}) == 1
    assert _parse_openfake_label({"label": "unknown"}) is None
