"""Track A Runner for E3: Strict 3-Fold Leave-One-Generator-Out (LOGO).

Supports:
  * `clip_all_folds`: Instant 3-fold LOGO on cached 120k L2-norm CLIP embeddings (~10s CPU!)
  * `efficientnet_b0` / `dual_branch` per fold & seed with mandatory seen-only validation
    verified by `verify_logo_fold_zero_leakage`.
"""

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
from src.data.logo import LOGO_FOLDS, build_logo_fold_splits
from src.models.clip_probe import fit_and_eval_clip_probe


def run_clip_logo_all_folds(
    meta_df: pd.DataFrame,
    clip_cache_path: Path,
    out_dir: Path,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> None:
    """Run strict 3-Fold LOGO for Frozen CLIP ViT-L/14 using cached 120k embeddings."""
    cached = np.load(clip_cache_path, allow_pickle=True)
    embs = cached["embeddings"]
    labels = cached["labels"]
    gens = cached["generators"].astype(str)
    splits = cached["splits"].astype(str)
    sids = cached["source_ids"].astype(str)

    for held_out in LOGO_FOLDS:
        # Build & verify zero-leakage fold on metadata_df first
        tr_df, va_df, te_df = build_logo_fold_splits(meta_df, held_out)
        seen_gens = set(tr_df["generator"].astype(str).unique())
        assert held_out not in seen_gens

        tr_mask = (splits == "train") & np.isin(gens, list(seen_gens))
        va_mask = (splits == "val") & np.isin(gens, list(seen_gens))
        te_mask = (splits == "test") & np.isin(gens, [held_out, "wiki"])

        # Hard zero-leakage assertions on exact numpy masks
        assert held_out not in set(gens[tr_mask])
        assert held_out not in set(gens[va_mask])
        assert len(set(sids[tr_mask]) & set(sids[va_mask])) == 0
        assert len(set(sids[tr_mask]) & set(sids[te_mask])) == 0
        assert len(set(sids[va_mask]) & set(sids[te_mask])) == 0

        _, m = fit_and_eval_clip_probe(
            embeddings=embs,
            labels=labels,
            generators=gens,
            train_mask=tr_mask,
            val_mask=va_mask,
            test_mask=te_mask,
            drive_project_dir=out_dir,
            exp_id=f"E3_LOGO_{held_out}",
            model_tag="clip_vit_l14",
            seed=seed,
            n_bootstrap=n_bootstrap,
        )
        print(
            f"[E3_LOGO/{held_out}] clip_vit_l14 s{seed}: "
            f"AUC={m['roc_auc']:.4f} [{m['auc_ci_low']:.4f},{m['auc_ci_high']:.4f}] "
            f"EER={m['eer']:.4f} Acc@tau_val={m['acc_val_thresh']:.4f} "
            f"Acc@oracle={m['acc_oracle']:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E3 Strict 3-Fold LOGO")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--png-root", default="/content/dff_png")
    parser.add_argument("--fold", choices=list(LOGO_FOLDS) + ["all"], default="all")
    parser.add_argument(
        "--arch",
        choices=["clip", "efficientnet_b0", "dual_branch", "e9_b", "e9_full"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    load_secrets(local_env_path=REPO_ROOT / ".env")
    os.environ["DRIVE_PROJECT_DIR"] = str(Path(args.output_dir).resolve())
    cfg = load_config(args.config, repo_root=REPO_ROOT)
    out_dir = Path(cfg["paths"]["drive_project_dir"])
    meta_df = pd.read_csv(args.metadata_csv)

    if args.arch == "clip":
        clip_cache = out_dir / "preds" / "clip_vit_l14_dff_embeddings.npz"
        run_clip_logo_all_folds(
            meta_df,
            clip_cache_path=clip_cache,
            out_dir=out_dir,
            seed=args.seed,
            n_bootstrap=int(cfg["project"]["bootstrap_samples"]),
        )
        return

    folds = list(LOGO_FOLDS) if args.fold == "all" else [args.fold]

    if args.arch in ("e9_b", "e9_full"):
        from scripts.run_e9 import train_e9_variant

        clip_cache = out_dir / "preds" / "clip_vit_l14_dff_embeddings.npz"
        for held_out in folds:
            train_df, val_df, test_df = build_logo_fold_splits(meta_df, held_out)
            exp_id = f"E3_LOGO_{held_out}"
            res = train_e9_variant(
                meta_df=meta_df,
                cfg=cfg,
                variant=args.arch,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                png_root=args.png_root,
                clip_cache_path=clip_cache,
                exp_id=exp_id,
                train_df_override=train_df,
                val_df_override=val_df,
                test_df_override=test_df,
            )
            m = res["metrics"]
            print(
                f"[{exp_id}] {args.arch} s{args.seed}: AUC={m['roc_auc']:.4f} "
                f"EER={m['eer']:.4f} Acc@tau_val={m['acc_val_thresh']:.4f} "
                f"Acc@oracle={m['acc_oracle']:.4f}",
                flush=True,
            )
        return

    from src.train.engine import train_cnn_experiment

    for held_out in folds:
        train_df, val_df, test_df = build_logo_fold_splits(meta_df, held_out)
        exp_id = f"E3_LOGO_{held_out}"
        res = train_cnn_experiment(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            cfg=cfg,
            exp_id=exp_id,
            arch=args.arch,
            model_tag=args.arch,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            png_root_override=args.png_root,
        )
        m = res["metrics"]
        print(
            f"[{exp_id}] {args.arch} s{args.seed}: AUC={m['roc_auc']:.4f} "
            f"EER={m['eer']:.4f} Acc@tau_val={m['acc_val_thresh']:.4f} "
            f"Acc@oracle={m['acc_oracle']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
