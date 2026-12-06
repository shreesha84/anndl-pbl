"""Track A Runner for E5 (Distortion-Augmented Retraining + E4 Re-eval) and E7 (4 Ablations on 50k)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, load_secrets
from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor
from src.data.splits import verify_zero_leakage
from src.eval.distortions import DISTORTION_GRID, apply_fixed_distortion
from src.eval.metrics import evaluate_predictions
from src.persistence import append_metrics_row, ensure_project_dirs, save_predictions_npz
from src.train.engine import build_model_and_mode, get_amp_config, train_cnn_experiment


def build_stratified_50k_subset(meta_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Build an exact 50,000-image subset (12,500 source_ids x 4 classes) preserving
    the exact 70/15/15 zero-leakage splits from master metadata.csv.
    """
    rng = np.random.default_rng(seed)
    targets = {"train": 8750, "val": 1875, "test": 1875}  # sum = 12,500 source_ids -> 50,000 imgs
    chosen_ids = set()
    for sp, k in targets.items():
        sp_ids = np.sort(meta_df.loc[meta_df["split"] == sp, "source_id"].astype(str).unique())
        assert len(sp_ids) >= k, f"Not enough source_ids in {sp}: {len(sp_ids)} < {k}"
        sel = rng.choice(sp_ids, size=k, replace=False)
        chosen_ids.update(sel.tolist())

    sub = meta_df[meta_df["source_id"].astype(str).isin(chosen_ids)].reset_index(drop=True)
    verify_zero_leakage(sub)
    assert len(sub) == 50000, f"Expected 50000 rows, got {len(sub)}"
    return sub


class _CNNDistortedDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, family: str, param: float, png_root: str) -> None:
        self.df = df.reset_index(drop=True)
        self.family = family
        self.param = param
        root = Path(png_root)
        self.paths = [str(root / rp) for rp in self.df["rel_png_path"].astype(str)]
        self.labels = self.df["label"].to_numpy(dtype=np.int64)
        self.gens = self.df["generator"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from PIL import Image

        with Image.open(self.paths[idx]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        dist = apply_fixed_distortion(rgb, self.family, self.param, sample_idx=idx)
        return {
            "rgb": rgb_uint8_to_imagenet_tensor(dist),
            "gray": rgb_uint8_to_dct_gray_tensor(dist),
            "label": int(self.labels[idx]),
            "generator": self.gens[idx],
        }


@torch.no_grad()
def eval_e5_models_on_distortion_grid(
    ckpt_paths: List[Path],
    test_df: pd.DataFrame,
    out_dir: Path,
    png_root: str,
    batch_size: int = 256,
    num_workers: int = 8,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Single-pass evaluation of both E5 distortion-augmented CNNs across all 13 E4 distortions."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, _ = get_amp_config(dev)

    loaded = []
    for p in ckpt_paths:
        ckpt = torch.load(p, map_location=dev, weights_only=False)
        model, mode = build_model_and_mode(
            arch=ckpt["arch"], pretrained=False, use_aux=bool(ckpt.get("use_aux", True))
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(dev)
        model.eval()
        loaded.append(
            {
                "model": model,
                "mode": mode,
                "tag": ckpt.get("model_tag", ckpt["arch"]),
                "seed": int(ckpt.get("seed", 42)),
                "tau_val": float(ckpt.get("tau_val", 0.5)),
            }
        )

    rows: List[Dict[str, Any]] = []
    for family, dist_name, param in DISTORTION_GRID:
        ds = _CNNDistortedDataset(test_df, family, param, png_root)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda")
        )
        logits_map = {m["tag"]: [] for m in loaded}
        y_list, g_list = [], []
        for batch in tqdm(loader, desc=f"[E5->E4] {dist_name}", unit="batch", leave=False):
            rgb = batch["rgb"].to(dev, non_blocking=True)
            gray = batch["gray"].to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                for m in loaded:
                    if m["mode"] == "spatial":
                        o = m["model"](rgb)["main"].squeeze(-1)
                    else:
                        o = m["model"](rgb, gray)["main"].squeeze(-1)
                    logits_map[m["tag"]].append(o.float().cpu().numpy())
            y_list.append(batch["label"].numpy().astype(np.int64))
            g_list.extend(batch["generator"])

        y_true = np.concatenate(y_list, axis=0)
        gens = np.asarray(g_list, dtype=str)
        for m in loaded:
            logits = np.concatenate(logits_map[m["tag"]], axis=0)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
            metrics = evaluate_predictions(
                y_true, probs, tau_val=m["tau_val"], n_bootstrap=n_bootstrap, seed=m["seed"]
            )
            preds_path = save_predictions_npz(
                drive_project_dir=out_dir,
                exp_id="E5_E4",
                model_name=f"{m['tag']}_{dist_name}",
                seed=m["seed"],
                probs=probs,
                logits=logits,
                labels=y_true,
                generators=gens,
            )
            row = {
                "exp_id": "E5_E4",
                "model": m["tag"],
                "seed": m["seed"],
                "split": f"test_{dist_name}",
                "distortion_family": family,
                "distortion_name": dist_name,
                "distortion_param": param,
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                "preds_path": str(preds_path),
            }
            append_metrics_row(out_dir, row)
            rows.append(row)
        print(
            f"  [E5->E4/{dist_name}] "
            + ", ".join(f"{r['model']}={r['roc_auc']:.4f}" for r in rows[-len(loaded) :]),
            flush=True,
        )

    e5_df = pd.DataFrame(rows)
    e5_csv = out_dir / "eda" / "e5_distortion_results.csv"
    e5_df.to_csv(e5_csv, index=False)
    return e5_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track A E5 and E7")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--png-root", default="/content/dff_png")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--stage",
        choices=[
            "e5_effnet",
            "e5_dual",
            "e5_eval_e4",
            "e7_spatial_only",
            "e7_freq_only",
            "e7_fusion_with_aux",
            "e7_fusion_no_aux",
        ],
        required=True,
    )
    args = parser.parse_args()

    load_secrets(local_env_path=REPO_ROOT / ".env")
    os.environ["DRIVE_PROJECT_DIR"] = str(Path(args.output_dir).resolve())
    cfg = load_config(args.config, repo_root=REPO_ROOT)
    out_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(out_dir)

    meta_df = pd.read_csv(args.metadata_csv)
    seed = int(cfg["project"]["single_seed"])  # 42

    if args.stage == "e5_effnet":
        train_cnn_experiment(
            meta_df[meta_df["split"] == "train"],
            meta_df[meta_df["split"] == "val"],
            meta_df[meta_df["split"] == "test"],
            cfg, exp_id="E5", arch="efficientnet_b0", model_tag="efficientnet_b0_distaug",
            seed=seed, epochs=args.epochs, batch_size=args.batch_size,
            distortion_aug=True, num_workers=args.num_workers, png_root_override=args.png_root,
        )
    elif args.stage == "e5_dual":
        train_cnn_experiment(
            meta_df[meta_df["split"] == "train"],
            meta_df[meta_df["split"] == "val"],
            meta_df[meta_df["split"] == "test"],
            cfg, exp_id="E5", arch="dual_branch", model_tag="dual_branch_distaug",
            seed=seed, epochs=args.epochs, batch_size=args.batch_size,
            distortion_aug=True, num_workers=args.num_workers, png_root_override=args.png_root,
        )
    elif args.stage == "e5_eval_e4":
        ckpts = [
            dirs["checkpoints"] / f"E5_efficientnet_b0_distaug_{seed}.pt",
            dirs["checkpoints"] / f"E5_dual_branch_distaug_{seed}.pt",
        ]
        eval_e5_models_on_distortion_grid(
            ckpt_paths=ckpts,
            test_df=meta_df[meta_df["split"] == "test"],
            out_dir=out_dir,
            png_root=args.png_root,
            batch_size=256,
            num_workers=args.num_workers,
            n_bootstrap=int(cfg["project"]["bootstrap_samples"]),
        )
    else:
        # E7: 4 Ablations on identical stratified 50k zero-leakage subset
        sub_df = build_stratified_50k_subset(meta_df, seed=seed)
        tr_df = sub_df[sub_df["split"] == "train"]
        va_df = sub_df[sub_df["split"] == "val"]
        te_df = sub_df[sub_df["split"] == "test"]
        stage_map = {
            "e7_spatial_only": ("efficientnet_b0", "spatial_only", True),
            "e7_freq_only": ("freq_only", "freq_only", False),
            "e7_fusion_with_aux": ("dual_branch", "fusion_with_aux", True),
            "e7_fusion_no_aux": ("dual_branch", "fusion_no_aux", False),
        }
        arch, tag, use_aux = stage_map[args.stage]
        train_cnn_experiment(
            tr_df, va_df, te_df, cfg,
            exp_id="E7", arch=arch, model_tag=tag, use_aux=use_aux,
            seed=seed, epochs=args.epochs, batch_size=args.batch_size,
            distortion_aug=False, num_workers=args.num_workers, png_root_override=args.png_root,
        )


if __name__ == "__main__":
    main()
