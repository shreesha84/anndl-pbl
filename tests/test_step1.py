"""Automated unit tests for Step 1: Config, Safe Unzip, Forensic EDA, and E0 Baseline."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import load_config
from src.data.download import extract_dff_zips
from src.data.eda_e0 import compute_forensic_summary, run_step1_pipeline, scan_dff_raw


def _make_synthetic_dff_zips(raw_dir: Path, n_per_class: int = 20) -> None:
    """Create 4 realistic DFF zip archives with an intentional resolution/format shortcut."""
    rng = np.random.default_rng(42)
    specs = {
        # Reals: variable-size JPEGs (simulating IMDB-WIKI)
        "wiki": {"fmt": "JPEG", "ext": "jpg", "nested": True, "sizes": [(256, 256), (312, 340), (400, 380)]},
        # Fakes: fixed 512x512 PNGs / JPEGs (simulating diffusion outputs)
        "inpainting": {"fmt": "PNG", "ext": "png", "nested": True, "sizes": [(512, 512)]},
        "insight": {"fmt": "JPEG", "ext": "jpg", "nested": False, "sizes": [(512, 512)]},
        "text2img": {"fmt": "PNG", "ext": "png", "nested": False, "sizes": [(512, 512)]},
    }

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_img_dir = raw_dir / "_tmp_gen"
    tmp_img_dir.mkdir(exist_ok=True)

    for cls_name, spec in specs.items():
        zip_path = raw_dir / f"{cls_name}.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for i in range(n_per_class):
                w, h = spec["sizes"][i % len(spec["sizes"])]
                arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                # Use distinct source_ids per image (with shared IDs across wiki/inpainting/insight)
                sid = f"face_{i:04d}" if cls_name != "text2img" else f"prompt_{i:04d}"
                fname = f"{sid}.{spec['ext']}"
                tmp_file = tmp_img_dir / f"{cls_name}_{fname}"
                Image.fromarray(arr).save(tmp_file, format=spec["fmt"])
                arcname = f"{cls_name}/{fname}" if spec["nested"] else fname
                zf.write(tmp_file, arcname=arcname)
                tmp_file.unlink()
    tmp_img_dir.rmdir()


def test_config_loads_and_validates_imbalance_rule() -> None:
    cfg = load_config("configs/track_a.yaml")
    assert cfg["project"]["track"] == "track_a"
    assert cfg["imbalance"]["cnn_strategy"] in ("pos_weight", "weighted_sampler")
    assert cfg["datasets"]["dff"]["revision"] == "eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c"
    assert cfg["datasets"]["openfake"]["revision"] == "d55c35d7425ae688a161c5026000352e0e91d331"
    assert cfg["datasets"]["openfake"]["config_name"] == "core"
    assert cfg["datasets"]["openfake"]["split_name"] == "test"


def test_step1_end_to_end_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    staging = tmp_path / "staging"
    drive = tmp_path / "drive_project"
    monkeypatch.setenv("LOCAL_STAGING_DIR", str(staging))
    monkeypatch.setenv("DRIVE_PROJECT_DIR", str(drive))

    cfg = load_config("configs/track_a.yaml")
    # Speed up bootstrap in unit test
    cfg["project"]["bootstrap_samples"] = 100

    raw_dir = Path(cfg["paths"]["dff_raw_dir"])
    _make_synthetic_dff_zips(raw_dir, n_per_class=25)

    # 1. Extract zips & confirm no duplicate nested directories (e.g. wiki/wiki)
    counts = extract_dff_zips(cfg, remove_zips=False)
    assert counts == {"wiki": 25, "inpainting": 25, "insight": 25, "text2img": 25}
    assert not (raw_dir / "wiki" / "wiki").exists()
    assert not (raw_dir / "inpainting" / "inpainting").exists()

    # 2. Scan raw images
    df = scan_dff_raw(cfg, max_workers=4)
    assert len(df) == 100
    assert df["corrupt"].sum() == 0
    assert set(df["generator"].unique()) == {"wiki", "inpainting", "insight", "text2img"}

    # 3. Forensic summary & source_id overlap check
    forensic = compute_forensic_summary(df)
    assert forensic["source_id_overlap_matrix"]["wiki"]["inpainting"] == 25
    assert forensic["source_id_overlap_matrix"]["wiki"]["text2img"] == 0

    # 4. Full Step 1 pipeline + E0 shortcut detection
    summary = run_step1_pipeline(cfg)
    assert (drive / "eda" / "raw_inventory.csv").is_file()
    assert (drive / "eda" / "eda_e0_summary.json").is_file()
    assert (drive / "eda" / "e0_forensic_distributions.png").is_file()
    assert (drive / "preds" / "E0_logreg_42.npz").is_file()
    assert (drive / "preds" / "E0_lightgbm_42.npz").is_file()
    assert (drive / "metrics.csv").is_file()

    # Verify E0 caught the planted format/resolution shortcut
    e0 = summary["e0_shortcut_baseline"]
    assert e0["models"]["logreg"]["test_roc_auc"] > 0.90
    assert e0["models"]["lightgbm"]["test_roc_auc"] > 0.90
    assert e0["models"]["logreg"]["shortcut_detected"] is True
    assert "SHORTCUT DETECTED" in e0["forensic_verdict"]

    # Verify metrics.csv & JSON integrity
    metrics_df = pd.read_csv(drive / "metrics.csv")
    assert len(metrics_df) == 2
    assert set(metrics_df["model"]) == {"metadata_logreg", "metadata_lightgbm"}

    with (drive / "eda" / "eda_e0_summary.json").open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["track"] == "track_a"
