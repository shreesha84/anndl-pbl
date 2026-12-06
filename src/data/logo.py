"""E3: Strict 3-Fold Leave-One-Generator-Out (LOGO) Protocol (Section 6 & Section 8)."""

from __future__ import annotations

from typing import Tuple

import pandas as pd

LOGO_FOLDS = ("inpainting", "insight", "text2img")
ALL_FAKE_GENERATORS = ("inpainting", "insight", "text2img")
REAL_GENERATOR = "wiki"


def verify_logo_fold_zero_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    held_out_gen: str,
) -> None:
    """Enforce every strict LOGO invariant from Section 6 & Section 8:
    1. Held-out generator NEVER appears in train or val (seen-only validation!).
    2. Test set contains ONLY the held-out fake generator + held-out test `wiki` reals.
    3. Zero `source_id` overlap across train, val, and test.
    """
    if held_out_gen not in ALL_FAKE_GENERATORS:
        raise ValueError(f"Invalid held_out_gen='{held_out_gen}'; expected one of {ALL_FAKE_GENERATORS}")

    seen_fakes = set(ALL_FAKE_GENERATORS) - {held_out_gen}
    expected_seen = seen_fakes | {REAL_GENERATOR}

    tr_gens = set(train_df["generator"].astype(str).unique())
    va_gens = set(val_df["generator"].astype(str).unique())
    te_gens = set(test_df["generator"].astype(str).unique())

    assert held_out_gen not in tr_gens, f"LEAKAGE: {held_out_gen} found in LOGO train!"
    assert held_out_gen not in va_gens, f"LEAKAGE: {held_out_gen} found in LOGO val!"
    assert tr_gens == expected_seen, f"Unexpected LOGO train generators: {tr_gens} != {expected_seen}"
    assert va_gens == expected_seen, f"Unexpected LOGO val generators: {va_gens} != {expected_seen}"
    assert te_gens == {held_out_gen, REAL_GENERATOR}, (
        f"Unexpected LOGO test generators: {te_gens} != {{'{held_out_gen}', '{REAL_GENERATOR}'}}"
    )

    tr_ids = set(train_df["source_id"].astype(str))
    va_ids = set(val_df["source_id"].astype(str))
    te_ids = set(test_df["source_id"].astype(str))
    assert len(tr_ids & va_ids) == 0, "source_id leakage between LOGO train and val!"
    assert len(tr_ids & te_ids) == 0, "source_id leakage between LOGO train and test!"
    assert len(va_ids & te_ids) == 0, "source_id leakage between LOGO val and test!"


def build_logo_fold_splits(
    meta_df: pd.DataFrame, held_out_gen: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build `(train_df, val_df, test_df)` for a single strict LOGO fold."""
    if held_out_gen not in ALL_FAKE_GENERATORS:
        raise ValueError(f"Invalid held_out_gen='{held_out_gen}'")

    seen_gens = (set(ALL_FAKE_GENERATORS) - {held_out_gen}) | {REAL_GENERATOR}
    test_gens = {held_out_gen, REAL_GENERATOR}

    train_df = meta_df[
        (meta_df["split"] == "train") & (meta_df["generator"].isin(seen_gens))
    ].reset_index(drop=True)
    val_df = meta_df[
        (meta_df["split"] == "val") & (meta_df["generator"].isin(seen_gens))
    ].reset_index(drop=True)
    test_df = meta_df[
        (meta_df["split"] == "test") & (meta_df["generator"].isin(test_gens))
    ].reset_index(drop=True)

    verify_logo_fold_zero_leakage(train_df, val_df, test_df, held_out_gen)
    return train_df, val_df, test_df
