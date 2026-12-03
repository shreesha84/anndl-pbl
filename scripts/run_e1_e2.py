"""Track A runner for E1 (In-Domain Baselines) and E2 (Dual-Branch CNN)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, load_secrets
from src.models.clip_probe import (
    extract_and_cache_clip_embeddings,
    fit_and_eval_clip_probe,
)
from src.train.engine import train_cnn_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track A E1 and E2 on DFF")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--metadata-csv", required=True, help="Path to master metadata.csv")
    parser.add_argument("--output-dir", required=True, help="Persistent output dir")
    parser.add_argument("--png-root", default="/content/dff_png")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--only",
        choices=["all", "e1_clip", "e1_effnet", "e1_resnet", "e2_dual"],
        default="all",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional single seed override (runs only this seed when specified)",
    )
    args = parser.parse_args()

    load_secrets(local_env_path=REPO_ROOT / ".env")
    os.environ["DRIVE_PROJECT_DIR"] = str(Path(args.output_dir).resolve())
    cfg = load_config(args.config, repo_root=REPO_ROOT)
    out_dir = Path(cfg["paths"]["drive_project_dir"])

    df = pd.read_csv(args.metadata_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    seeds = [args.seed] if args.seed is not None else list(cfg["project"]["seeds"])
    single_seed = args.seed if args.seed is not None else int(cfg["project"]["single_seed"])

    results = []

    # 1. E1 Frozen CLIP ViT-L/14 Linear Probe (extract & cache once)
    if args.only in ("all", "e1_clip"):
        clip_cache = out_dir / "preds" / "clip_vit_l14_dff_embeddings.npz"
        extract_and_cache_clip_embeddings(
            metadata_df=df,
            cache_path=clip_cache,
            batch_size=256,
            num_workers=args.num_workers,
            png_root_override=args.png_root,
        )
        cached = np.load(clip_cache, allow_pickle=True)
        splits_arr = cached["splits"]
        _, clip_metrics = fit_and_eval_clip_probe(
            embeddings=cached["embeddings"],
            labels=cached["labels"],
            generators=cached["generators"],
            train_mask=(splits_arr == "train"),
            val_mask=(splits_arr == "val"),
            test_mask=(splits_arr == "test"),
            drive_project_dir=out_dir,
            exp_id="E1",
            model_tag="clip_vit_l14",
            seed=single_seed,
            n_bootstrap=int(cfg["project"]["bootstrap_samples"]),
        )
        print("[E1/clip_vit_l14] Test metrics:", json.dumps(clip_metrics, indent=2), flush=True)
        results.append({"exp_id": "E1", "model": "clip_vit_l14", "metrics": clip_metrics})

    # 2. E1 EfficientNet-B0 (3 seeds in Track A)
    if args.only in ("all", "e1_effnet"):
        for s in seeds:
            ckpt = out_dir / "checkpoints" / f"E1_efficientnet_b0_{s}.pt"
            if ckpt.is_file():
                print(f"[E1/efficientnet_b0/s{s}] Checkpoint exists; skipping.", flush=True)
                continue
            res = train_cnn_experiment(
                train_df, val_df, test_df, cfg,
                exp_id="E1", arch="efficientnet_b0", seed=s,
                epochs=args.epochs, batch_size=args.batch_size,
                num_workers=args.num_workers, png_root_override=args.png_root,
            )
            results.append(res)

    # 3. E1 ResNet-50 (1 seed in Track A)
    if args.only in ("all", "e1_resnet"):
        ckpt = out_dir / "checkpoints" / f"E1_resnet50_{single_seed}.pt"
        if not ckpt.is_file():
            res = train_cnn_experiment(
                train_df, val_df, test_df, cfg,
                exp_id="E1", arch="resnet50", seed=single_seed,
                epochs=args.epochs, batch_size=args.batch_size,
                num_workers=args.num_workers, png_root_override=args.png_root,
            )
            results.append(res)
        else:
            print(f"[E1/resnet50/s{single_seed}] Checkpoint exists; skipping.", flush=True)

    # 4. E2 Position-Preserving 2D DCT Dual-Branch CNN (3 seeds in Track A)
    if args.only in ("all", "e2_dual"):
        for s in seeds:
            ckpt = out_dir / "checkpoints" / f"E2_dual_branch_{s}.pt"
            if ckpt.is_file():
                print(f"[E2/dual_branch/s{s}] Checkpoint exists; skipping.", flush=True)
                continue
            res = train_cnn_experiment(
                train_df, val_df, test_df, cfg,
                exp_id="E2", arch="dual_branch", seed=s,
                epochs=args.epochs, batch_size=args.batch_size,
                num_workers=args.num_workers, png_root_override=args.png_root,
            )
            results.append(res)

    print("\n=== E1/E2 RUN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
