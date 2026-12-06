"""Mandatory Section 8 Unit Tests for E3 Strict 3-Fold LOGO Protocol."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from src.data.logo import LOGO_FOLDS, build_logo_fold_splits, verify_logo_fold_zero_leakage


def _make_synthetic_meta() -> pd.DataFrame:
    rows = []
    splits = ["train"] * 70 + ["val"] * 15 + ["test"] * 15
    for i, sp in enumerate(splits):
        sid = f"face_{i:04d}"
        for gen, lbl in [("wiki", 0), ("inpainting", 1), ("insight", 1), ("text2img", 1)]:
            rows.append(
                {
                    "path": f"/content/dff_png/{gen}/{sid}.png",
                    "label": lbl,
                    "generator": gen,
                    "source_id": sid,
                    "orig_w": 512,
                    "orig_h": 512,
                    "file_size": 35000,
                    "file_format": "JPEG",
                    "split": sp,
                }
            )
    return pd.DataFrame(rows)


def test_logo_all_3_folds_zero_leakage_synthetic() -> None:
    meta = _make_synthetic_meta()
    for held_out in LOGO_FOLDS:
        tr, va, te = build_logo_fold_splits(meta, held_out)
        verify_logo_fold_zero_leakage(tr, va, te, held_out)
        # Train: 70 source_ids x 3 seen classes = 210; Val: 15 x 3 = 45; Test: 15 x 2 = 30
        assert len(tr) == 210
        assert len(va) == 45
        assert len(te) == 30
        assert held_out not in set(va["generator"])
        assert held_out not in set(tr["generator"])


def test_logo_catches_held_out_leakage_in_val() -> None:
    meta = _make_synthetic_meta()
    tr, va, te = build_logo_fold_splits(meta, "insight")
    # Inject 1 leaked insight row into val -> must raise AssertionError!
    leaked_val = pd.concat([va, te[te["generator"] == "insight"].iloc[:1]], ignore_index=True)
    with pytest.raises(AssertionError):
        verify_logo_fold_zero_leakage(tr, leaked_val, te, "insight")


def test_logo_real_120k_metadata_zero_leakage() -> None:
    meta_path = Path(os.environ.get("METADATA_CSV", "outputs/deepfake_project/metadata.csv"))
    if not meta_path.is_file():
        pytest.skip("Real metadata.csv not present")
    meta = pd.read_csv(meta_path)
    for held_out in LOGO_FOLDS:
        tr, va, te = build_logo_fold_splits(meta, held_out)
        verify_logo_fold_zero_leakage(tr, va, te, held_out)
        # Exact Track A 120k LOGO counts:
        # Train = 21k x 3 = 63,000 | Val = 4.5k x 3 = 13,500 | Test = 4.5k x 2 = 9,000
        assert len(tr) == 63000
        assert len(va) == 13500
        assert len(te) == 9000
