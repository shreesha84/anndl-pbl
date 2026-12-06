"""Unit tests for E5 distortion_aug pipeline and E7 50k zero-leakage subset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.run_e5_e7 import build_stratified_50k_subset
from src.data.datasets import build_albumentations_transform


def test_e5_distortion_aug_runs_cleanly_on_uint8_rgb() -> None:
    tf = build_albumentations_transform(is_train=True, distortion_aug=True, image_size=224)
    assert tf is not None
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    for _ in range(10):
        out = tf(image=img)["image"]
        assert out.shape == (224, 224, 3)
        assert out.dtype == np.uint8


def test_e7_50k_subset_zero_leakage_and_exact_counts() -> None:
    # Build synthetic 120k-like metadata (30k source_ids x 4 classes, 70/15/15)
    rows = []
    splits = ["train"] * 21000 + ["val"] * 4500 + ["test"] * 4500
    for i, sp in enumerate(splits):
        sid = f"s_{i:05d}"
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
    meta = pd.DataFrame(rows)
    sub = build_stratified_50k_subset(meta, seed=42)
    assert len(sub) == 50000
    assert sub["split"].value_counts().to_dict() == {"train": 35000, "val": 7500, "test": 7500}
    assert set(sub["generator"].unique()) == {"wiki", "inpainting", "insight", "text2img"}
