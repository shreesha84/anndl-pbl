"""Unit tests for Step 2 (metadata.csv) and Step 3 (YuNet face crop -> 224 PNG)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import load_config
from src.data.preprocess import compute_square_crop_box, preprocess_dff_to_png
from src.data.splits import build_master_metadata, verify_zero_leakage


def test_compute_square_crop_box_in_bounds() -> None:
    # Near top-left corner should shift inside without exceeding bounds
    x1, y1, x2, y2 = compute_square_crop_box(400, 300, (5.0, 5.0, 60.0, 60.0), margin=1.3)
    assert 0 <= x1 < x2 <= 400
    assert 0 <= y1 < y2 <= 300
    assert (x2 - x1) == (y2 - y1)

    # Fallback centered square
    fx1, fy1, fx2, fy2 = compute_square_crop_box(600, 400, None, margin=1.3)
    assert (fx1, fy1, fx2, fy2) == (100, 0, 500, 400)


def test_step2_and_step3_handles_all_wiki_color_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    drive = tmp_path / "drive"
    monkeypatch.setenv("LOCAL_STAGING_DIR", str(staging))
    monkeypatch.setenv("DRIVE_PROJECT_DIR", str(drive))
    cfg = load_config("configs/track_a.yaml")

    raw_dir = Path(cfg["paths"]["dff_raw_dir"])
    rng = np.random.default_rng(7)

    # Include RGB, Grayscale (L), RGBA, and Palette (P) modes just like real wiki
    modes = [("RGB", "JPEG", "jpg"), ("L", "JPEG", "jpg"), ("RGBA", "PNG", "png"), ("P", "GIF", "gif")]
    rows = []
    for i in range(8):
        sid = f"id_{i:03d}"
        for gen, lbl in [("wiki", 0), ("inpainting", 1), ("insight", 1), ("text2img", 1)]:
            mode, fmt, ext = modes[i % len(modes)] if gen == "wiki" else ("RGB", "JPEG", "jpg")
            img_dir = raw_dir / gen
            img_dir.mkdir(parents=True, exist_ok=True)
            img_path = img_dir / f"{sid}.{ext}"
            arr = rng.integers(0, 256, size=(280, 240, 3), dtype=np.uint8)
            im = Image.fromarray(arr).convert(mode)
            im.save(img_path, format=fmt)
            rows.append(
                {
                    "path": str(img_path),
                    "rel_path": f"{gen}/{sid}.{ext}",
                    "label": lbl,
                    "generator": gen,
                    "source_id": sid,
                    "orig_w": 240,
                    "orig_h": 280,
                    "file_size": img_path.stat().st_size,
                    "file_format": fmt,
                    "corrupt": False,
                }
            )

    raw_df = pd.DataFrame(rows)
    meta_df, split_summary = build_master_metadata(raw_df, cfg)
    verify_zero_leakage(meta_df)
    assert split_summary["total_rows"] == 32

    out_df, prep_summary = preprocess_dff_to_png(meta_df, cfg, overwrite=True, num_workers=1)
    assert prep_summary["total_images"] == 32
    assert set(prep_summary["per_class_fallback"].keys()) == {"wiki", "inpainting", "insight", "text2img"}

    # Verify every output file is a valid 224x224 RGB PNG
    for p in out_df["path"]:
        with Image.open(p) as im:
            assert im.format == "PNG"
            assert im.size == (224, 224)
            assert im.mode == "RGB"
