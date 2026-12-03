"""CLI runner for Step 1: Download DFF, Forensic EDA, and E0 Metadata-Only Shortcut Audit."""

from __future__ import annotations

import argparse
import json
import os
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
from src.persistence import ensure_project_dirs, sync_file_to_drive


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 1 (Download, Forensic EDA, E0)")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Path to YAML config")
    parser.add_argument(
        "--local-staging-dir",
        default=None,
        help="Override LOCAL_STAGING_DIR (e.g. ./data for local execution)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override DRIVE_PROJECT_DIR (e.g. ./outputs/deepfake_project for local execution)",
    )
    parser.add_argument(
        "--remove-zips",
        action="store_true",
        help="Delete .zip files after extraction to save disk space",
    )
    args = parser.parse_args()

    # Load secrets first, then apply explicit CLI path overrides
    load_secrets(local_env_path=REPO_ROOT / ".env")
    if args.local_staging_dir:
        os.environ["LOCAL_STAGING_DIR"] = str(Path(args.local_staging_dir).resolve())
    if args.output_dir:
        os.environ["DRIVE_PROJECT_DIR"] = str(Path(args.output_dir).resolve())

    cfg = load_config(args.config, repo_root=REPO_ROOT)
    drive_dir = Path(cfg["paths"]["drive_project_dir"])
    ensure_project_dirs(drive_dir)
    sync_file_to_drive(REPO_ROOT / args.config, drive_dir, subdir="configs")

    print("=== 1. Verifying Hugging Face & Kaggle APIs ===")
    hf_report = verify_hf_datasets(cfg)
    kaggle_report = verify_kaggle_access(cfg)
    print("HF verification:", json.dumps(hf_report, indent=2))
    print("Kaggle verification:", json.dumps(kaggle_report, indent=2))

    print("\n=== 2. Downloading & Extracting OpenRL/DeepFakeFace ===")
    download_dff(cfg)
    counts = extract_dff_zips(cfg, remove_zips=args.remove_zips)
    print("Extracted image counts:", counts)

    print("\n=== 3. Running Forensic EDA & E0 Metadata-Only Shortcut Baseline ===")
    summary = run_step1_pipeline(cfg, hf_report=hf_report, kaggle_report=kaggle_report)

    print("\n=== STEP 1 COMPLETE ===")
    print("Forensic EDA:", json.dumps(summary["forensic_eda"], indent=2))
    print("E0 Shortcut Baseline:", json.dumps(summary["e0_shortcut_baseline"], indent=2))
    print("Artifacts:", json.dumps(summary["artifacts"], indent=2))


if __name__ == "__main__":
    main()
