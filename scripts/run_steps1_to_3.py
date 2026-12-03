"""End-to-end runner for Steps 1, 2, and 3 on Google Colab (or local)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, load_secrets
from src.data.download import (
    download_dff,
    extract_dff_zips,
    verify_hf_datasets,
    verify_kaggle_access,
)
from src.data.eda_e0 import run_step1_pipeline
from src.data.preprocess import preprocess_dff_to_png
from src.data.splits import build_master_metadata
from src.persistence import ensure_project_dirs, sync_file_to_drive


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Steps 1 -> 2 -> 3 (Track A)")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--local-staging-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--remove-zips", action="store_true")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    load_secrets(local_env_path=REPO_ROOT / ".env")
    if args.local_staging_dir:
        os.environ["LOCAL_STAGING_DIR"] = str(Path(args.local_staging_dir).resolve())
    if args.output_dir:
        os.environ["DRIVE_PROJECT_DIR"] = str(Path(args.output_dir).resolve())

    cfg = load_config(args.config, repo_root=REPO_ROOT)
    out_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(out_dir)
    sync_file_to_drive(REPO_ROOT / args.config, out_dir, subdir="configs")

    # === STEP 1: Verify APIs, Download DFF, Forensic EDA & E0 ===
    print("=== STEP 1: Verify APIs, Download DFF, Forensic EDA & E0 ===")
    hf_report = verify_hf_datasets(cfg)
    kaggle_report = verify_kaggle_access(cfg)
    download_dff(cfg)
    extract_dff_zips(cfg, remove_zips=args.remove_zips)
    step1_summary = run_step1_pipeline(
        cfg, hf_report=hf_report, kaggle_report=kaggle_report
    )
    print("E0 verdict:", step1_summary["e0_shortcut_baseline"]["forensic_verdict"])

    # === STEP 2: Master metadata.csv & Zero-Leakage source_id Split ===
    print("\n=== STEP 2: Master metadata.csv & Zero-Leakage Split ===")
    import pandas as pd

    raw_df = pd.read_csv(dirs["eda"] / "raw_inventory.csv")
    meta_df, split_summary = build_master_metadata(raw_df, cfg)
    meta_path = out_dir / "metadata.csv"
    meta_df.to_csv(meta_path, index=False)
    print("Split summary:", json.dumps(split_summary, indent=2))

    # Run mandatory test_splits.py on the real metadata.csv
    env = os.environ.copy()
    env["METADATA_CSV"] = str(meta_path)
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_splits.py", "-v"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
    )
    assert res.returncode == 0

    # === STEP 3: Fast YuNet Face Cropping -> 224x224 Lossless PNGs ===
    print("\n=== STEP 3: Fast YuNet Face Cropping -> 224x224 Lossless PNGs ===")
    final_meta_df, prep_summary = preprocess_dff_to_png(
        meta_df, cfg, overwrite=False, num_workers=args.num_workers
    )
    # Persist updated metadata.csv (now including face_detected & crop_fallback flags)
    final_meta_df.to_csv(meta_path, index=False)

    step23_summary = {
        "step2_splits": split_summary,
        "step3_preprocessing": prep_summary,
    }
    summary_path = dirs["eda"] / "step2_step3_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(step23_summary, f, indent=2)

    print("\n=== STEPS 1-3 COMPLETE ===")
    print(json.dumps(step23_summary, indent=2))


if __name__ == "__main__":
    main()
