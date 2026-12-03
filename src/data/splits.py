"""Step 2: Master Metadata Table & Zero-Leakage source_id Splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

REQUIRED_METADATA_COLUMNS = [
    "path",
    "label",
    "generator",
    "source_id",
    "orig_w",
    "orig_h",
    "file_size",
    "file_format",
    "split",
]


def assign_source_id_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test splits strictly by unique `source_id`.

    Every image sharing a `source_id` across `wiki`, `inpainting`, `insight`,
    and `text2img` is assigned to the exact same split, guaranteeing zero
    source/identity leakage across train, val, and test.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio}+{val_ratio}+{test_ratio}"
        )

    out = df.copy()
    if "corrupt" in out.columns:
        out = out[~out["corrupt"].astype(bool)].reset_index(drop=True)

    unique_ids = np.sort(out["source_id"].astype(str).unique())
    n_ids = len(unique_ids)
    if n_ids < 3:
        raise ValueError(f"Need at least 3 unique source_ids to split, got {n_ids}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_ids)

    n_train = int(round(n_ids * train_ratio))
    n_val = int(round(n_ids * val_ratio))
    # Guarantee at least 1 id in each split for small synthetic tests
    n_train = max(1, min(n_train, n_ids - 2))
    n_val = max(1, min(n_val, n_ids - n_train - 1))

    train_ids = set(perm[:n_train])
    val_ids = set(perm[n_train : n_train + n_val])
    test_ids = set(perm[n_train + n_val :])

    # Hard zero-leakage assertions
    assert len(train_ids & val_ids) == 0, "Leakage detected between train and val!"
    assert len(train_ids & test_ids) == 0, "Leakage detected between train and test!"
    assert len(val_ids & test_ids) == 0, "Leakage detected between val and test!"

    split_map: Dict[str, str] = {}
    for sid in train_ids:
        split_map[sid] = "train"
    for sid in val_ids:
        split_map[sid] = "val"
    for sid in test_ids:
        split_map[sid] = "test"

    out["split"] = out["source_id"].astype(str).map(split_map)
    assert out["split"].isna().sum() == 0, "Unassigned split rows found!"
    return out


def build_master_metadata(
    raw_inventory_df: pd.DataFrame,
    cfg: Dict[str, Any],
    seed: int | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build master `metadata.csv` with canonical PNG paths and zero-leakage splits."""
    dff_cfg = cfg["datasets"]["dff"]
    ratios = dff_cfg["split_ratios"]
    split_seed = int(seed if seed is not None else cfg["project"]["single_seed"])
    png_root = Path(cfg["paths"]["dff_png_dir"])

    df = assign_source_id_splits(
        raw_inventory_df,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=split_seed,
    )

    # Preserve original raw path and assign deterministic lossless PNG target paths
    df["raw_path"] = df["path"].astype(str)
    rel_png_paths = [
        Path(rp).with_suffix(".png").as_posix() for rp in df["rel_path"].astype(str)
    ]
    df["rel_png_path"] = rel_png_paths
    df["path"] = [str(png_root / rp) for rp in rel_png_paths]

    # Order required spec columns first, keep forensic extras right after
    extra_cols = [c for c in df.columns if c not in REQUIRED_METADATA_COLUMNS]
    df = df[REQUIRED_METADATA_COLUMNS + extra_cols]

    # Verify zero overlap across splits on the final table
    verify_zero_leakage(df)

    summary = {
        "total_rows": int(len(df)),
        "unique_source_ids": int(df["source_id"].nunique()),
        "split_counts": df["split"].value_counts().to_dict(),
        "split_by_generator": {
            str(s): g["generator"].value_counts().to_dict()
            for s, g in df.groupby("split")
        },
        "split_seed": split_seed,
    }
    return df, summary


def verify_zero_leakage(df: pd.DataFrame) -> None:
    """Assert required columns exist and train/val/test have zero `source_id` overlap."""
    missing = [c for c in REQUIRED_METADATA_COLUMNS if c not in df.columns]
    if missing:
        raise AssertionError(f"metadata.csv missing required columns: {missing}")

    train_ids = set(df.loc[df["split"] == "train", "source_id"].astype(str))
    val_ids = set(df.loc[df["split"] == "val", "source_id"].astype(str))
    test_ids = set(df.loc[df["split"] == "test", "source_id"].astype(str))

    assert len(train_ids) > 0 and len(val_ids) > 0 and len(test_ids) > 0, (
        "One or more splits are empty!"
    )
    assert len(train_ids & val_ids) == 0, "source_id overlap between train and val!"
    assert len(train_ids & test_ids) == 0, "source_id overlap between train and test!"
    assert len(val_ids & test_ids) == 0, "source_id overlap between val and test!"
