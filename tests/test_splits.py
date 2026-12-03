"""Mandatory Step 2 Unit Test: Zero `source_id` overlap across train/val/test."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import (
    REQUIRED_METADATA_COLUMNS,
    assign_source_id_splits,
    verify_zero_leakage,
)


def _assert_plan_zero_overlap(df: pd.DataFrame) -> None:
    """Exact assertions specified in Step 2 of the implementation plan."""
    missing = [c for c in REQUIRED_METADATA_COLUMNS if c not in df.columns]
    assert not missing, f"Missing required columns: {missing}"

    train_ids = df.loc[df["split"] == "train", "source_id"].astype(str).tolist()
    val_ids = df.loc[df["split"] == "val", "source_id"].astype(str).tolist()
    test_ids = df.loc[df["split"] == "test", "source_id"].astype(str).tolist()

    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0


def test_source_id_split_zero_overlap_synthetic() -> None:
    rows = []
    for i in range(100):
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
                }
            )
    df = pd.DataFrame(rows)
    split_df = assign_source_id_splits(df, 0.70, 0.15, 0.15, seed=42)
    _assert_plan_zero_overlap(split_df)
    verify_zero_leakage(split_df)

    # Exact 70 / 15 / 15 counts (400 rows -> 280 / 60 / 60)
    counts = split_df["split"].value_counts().to_dict()
    assert counts == {"train": 280, "val": 60, "test": 60}
    for sp in ("train", "val", "test"):
        gens = set(split_df.loc[split_df["split"] == sp, "generator"])
        assert gens == {"wiki", "inpainting", "insight", "text2img"}


def test_real_metadata_csv_zero_overlap() -> None:
    """Validate the real `metadata.csv` whenever present (Colab or local)."""
    env_path = os.environ.get("METADATA_CSV")
    candidates = [
        Path(env_path) if env_path else None,
        Path("/content/drive/MyDrive/deepfake_project/metadata.csv"),
        Path("outputs/deepfake_project/metadata.csv"),
    ]
    meta_path = next((p for p in candidates if p is not None and p.is_file()), None)
    if meta_path is None:
        pytest.skip("Real metadata.csv not generated yet.")

    df = pd.read_csv(meta_path)
    _assert_plan_zero_overlap(df)
    verify_zero_leakage(df)
    assert len(df) > 0
