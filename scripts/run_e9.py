"""Track A Runner for E9 (Publishable Novelty):
Spectrum-Gated Frozen CLIP ViT-L/14 + YCbCr Position-Preserving 2D DCT + Forensic Debiasing.

Enforces strict input alignment:
  * `e9_a`, `e9_b`: uses cached clean L2-norm CLIP embeddings + un-normalized [0,1] RGB
  * `e9_full`: applies Forensic Debiasing (ToGray p=0.10 + distortions) and passes the
    exact same augmented image through BOTH frozen CLIP (torch.no_grad) and YCbCr DCT!
  * E4 & E6 eval: always passes distorted / external images live through frozen CLIP
    and logs mean +- std of the learned gate alpha(x) per distortion level.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, load_secrets
from src.data.datasets import compute_imbalance_controls
from src.eval.cross_dataset import (
    prepare_kaggle_140k_eval_df,
    prepare_openfake_face_slice,
)
from src.eval.distortions import DISTORTION_GRID, apply_fixed_distortion
from src.eval.metrics import evaluate_predictions, find_optimal_threshold
from src.models.spectrum_gated_hybrid import SpectrumGatedCLIPDCTHybrid
from src.persistence import append_metrics_row, ensure_project_dirs, save_predictions_npz
from src.train.engine import get_amp_config, set_seed


def build_e9_debias_transform(is_train: bool) -> Optional[A.Compose]:
    """Forensic Debiasing augmentation for E9-full:
    * Random ToGray(p=0.10) matches the discovered 9.5% grayscale-real confounder in DFF wiki
    * Distortion augmentation (JPEG 30-95, blur, noise, down-up resize) trains the spectrum gate
      alpha(x) to detect degraded spectra and shift weight to Frozen CLIP!
    """
    if not is_train:
        return None
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.ToGray(p=0.10),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.4),
            A.ImageCompression(quality_range=(30, 95), p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), sigma_limit=(0.5, 2.0), p=0.35),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.35),
            A.Downscale(scale_range=(0.25, 0.75), p=0.35),
        ]
    )


class E9Dataset(Dataset):
    """Dataset for E9 supporting cached CLIP embeddings (e9_a/e9_b) or live CLIP inputs (e9_full/E4/E6)."""

    def __init__(
        self,
        df: pd.DataFrame,
        png_root_override: Optional[str | Path] = None,
        cached_clip_embs: Optional[np.ndarray] = None,
        clip_preprocess: Any = None,
        transform: Optional[A.Compose] = None,
        distortion: Optional[Tuple[str, float]] = None,
        resize_224: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.cached_clip_embs = cached_clip_embs
        self.clip_preprocess = clip_preprocess
        self.transform = transform
        self.distortion = distortion
        self.resize_224 = resize_224

        if png_root_override is not None and "rel_png_path" in self.df.columns:
            root = Path(png_root_override)
            self.paths = [str(root / rp) for rp in self.df["rel_png_path"].astype(str)]
        else:
            self.paths = self.df["path"].astype(str).tolist()

        self.labels = self.df["label"].to_numpy(dtype=np.float32)
        self.generators = self.df["generator"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        with Image.open(self.paths[idx]) as im:
            pil_rgb = im.convert("RGB")
            if self.resize_224 and pil_rgb.size != (224, 224):
                pil_rgb = pil_rgb.resize((224, 224), Image.BICUBIC)
            rgb = np.asarray(pil_rgb, dtype=np.uint8)

        if self.distortion is not None:
            rgb = apply_fixed_distortion(rgb, self.distortion[0], self.distortion[1], sample_idx=idx)
        elif self.transform is not None:
            rgb = self.transform(image=rgb)["image"]

        # Un-normalized [0, 1] RGB tensor (3, 224, 224) for YCbCr / Grayscale DCT
        rgb01 = torch.from_numpy(np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1)))
        item: Dict[str, Any] = {
            "rgb01": rgb01,
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
            "generator": self.generators[idx],
        }
        if self.cached_clip_embs is not None:
            item["clip_emb"] = torch.from_numpy(self.cached_clip_embs[idx].astype(np.float32))
        else:
            assert self.clip_preprocess is not None
            item["clip_img"] = self.clip_preprocess(Image.fromarray(rgb))
        return item


@torch.no_grad()
def _encode_clip_live(
    clip_encoder: nn.Module, clip_img: torch.Tensor, dev: torch.device, amp_enabled: bool, amp_dtype: torch.dtype
) -> torch.Tensor:
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
        feats = clip_encoder.encode_image(clip_img.to(dev, non_blocking=True))
    feats = feats.float()
    return feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)


@torch.no_grad()
def predict_e9_loader(
    model: SpectrumGatedCLIPDCTHybrid,
    loader: DataLoader,
    dev: torch.device,
    clip_encoder: Optional[nn.Module] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strict eval-mode inference returning `(logits, probs, labels, generators, alphas)`."""
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(dev)
    all_logits, all_labels, all_gens, all_alphas = [], [], [], []

    for batch in loader:
        rgb01 = batch["rgb01"].to(dev, non_blocking=True)
        if "clip_emb" in batch:
            clip_emb = batch["clip_emb"].to(dev, non_blocking=True)
        else:
            assert clip_encoder is not None
            clip_emb = _encode_clip_live(clip_encoder, batch["clip_img"], dev, amp_enabled, amp_dtype)

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(clip_emb, rgb01)
            logits = out["main"].squeeze(-1)
            alpha = out["alpha"].squeeze(-1)
        all_logits.append(logits.float().cpu().numpy())
        all_alphas.append(alpha.float().cpu().numpy())
        all_labels.append(batch["label"].numpy().astype(np.int64))
        all_gens.extend(batch["generator"])

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -60.0, 60.0)))
    return (
        logits_np,
        probs_np,
        np.concatenate(all_labels, axis=0),
        np.asarray(all_gens, dtype=str),
        np.concatenate(all_alphas, axis=0),
    )


def train_e9_variant(
    meta_df: pd.DataFrame,
    cfg: Dict[str, Any],
    variant: str,
    seed: int = 42,
    epochs: int = 8,
    batch_size: int = 128,
    num_workers: int = 8,
    png_root: str = "/content/dff_png",
    clip_cache_path: Optional[Path] = None,
    exp_id: str = "E9",
    train_df_override: Optional[pd.DataFrame] = None,
    val_df_override: Optional[pd.DataFrame] = None,
    test_df_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Train one E9 variant (`e9_a`, `e9_b`, or `e9_full`) and persist checkpoint + `.npz` + metrics."""
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = get_amp_config(dev)
    out_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(out_dir)

    tr_df = train_df_override if train_df_override is not None else meta_df[meta_df["split"] == "train"].reset_index(drop=True)
    va_df = val_df_override if val_df_override is not None else meta_df[meta_df["split"] == "val"].reset_index(drop=True)
    te_df = test_df_override if test_df_override is not None else meta_df[meta_df["split"] == "test"].reset_index(drop=True)

    use_live_clip = variant == "e9_full"
    clip_encoder = None
    clip_preprocess = None
    tr_embs = va_embs = te_embs = None

    if use_live_clip:
        import open_clip

        clip_encoder, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        clip_encoder = clip_encoder.to(dev)
        clip_encoder.eval()
        for p in clip_encoder.parameters():
            p.requires_grad = False
        # Still use cached clean CLIP embeddings for fast val/test if available!
        if clip_cache_path and clip_cache_path.is_file():
            cached = np.load(clip_cache_path, allow_pickle=True)
            key_to_idx = {
                (str(g), str(s)): i
                for i, (g, s) in enumerate(zip(cached["generators"], cached["source_ids"]))
            }
            va_embs = cached["embeddings"][[key_to_idx[(g, s)] for g, s in zip(va_df["generator"], va_df["source_id"])]]
            te_embs = cached["embeddings"][[key_to_idx[(g, s)] for g, s in zip(te_df["generator"], te_df["source_id"])]]
    else:
        assert clip_cache_path and clip_cache_path.is_file(), "e9_a/e9_b require cached CLIP embeddings!"
        cached = np.load(clip_cache_path, allow_pickle=True)
        key_to_idx = {
            (str(g), str(s)): i
            for i, (g, s) in enumerate(zip(cached["generators"], cached["source_ids"]))
        }
        tr_embs = cached["embeddings"][[key_to_idx[(g, s)] for g, s in zip(tr_df["generator"], tr_df["source_id"])]]
        va_embs = cached["embeddings"][[key_to_idx[(g, s)] for g, s in zip(va_df["generator"], va_df["source_id"])]]
        te_embs = cached["embeddings"][[key_to_idx[(g, s)] for g, s in zip(te_df["generator"], te_df["source_id"])]]

    train_tf = build_e9_debias_transform(is_train=True) if variant == "e9_full" else None
    train_ds = E9Dataset(tr_df, png_root_override=png_root, cached_clip_embs=tr_embs, clip_preprocess=clip_preprocess, transform=train_tf)
    val_ds = E9Dataset(va_df, png_root_override=png_root, cached_clip_embs=va_embs, clip_preprocess=clip_preprocess)
    test_ds = E9Dataset(te_df, png_root_override=png_root, cached_clip_embs=te_embs, clip_preprocess=clip_preprocess)

    sampler, pos_weight = compute_imbalance_controls(train_ds.labels, strategy=cfg["imbalance"]["cnn_strategy"])
    assert (sampler is None) ^ (pos_weight is None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler, num_workers=num_workers, pin_memory=(dev.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda"))

    model = SpectrumGatedCLIPDCTHybrid(variant=variant, image_size=224).to(dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(dev) if pos_weight is not None else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_path = dirs["checkpoints"] / f"{exp_id}_{variant}_{seed}.pt"
    best_val_auc, best_tau_val, best_epoch, no_imp = -1.0, 0.5, 0, 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, n_seen = 0.0, 0
        for batch in tqdm(train_loader, desc=f"[{exp_id}/{variant}/s{seed}] Ep {epoch}/{epochs}", leave=False):
            y = batch["label"].to(dev, non_blocking=True)
            rgb01 = batch["rgb01"].to(dev, non_blocking=True)
            if "clip_emb" in batch:
                clip_emb = batch["clip_emb"].to(dev, non_blocking=True)
            else:
                assert clip_encoder is not None
                clip_emb = _encode_clip_live(clip_encoder, batch["clip_img"], dev, amp_enabled, amp_dtype)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(clip_emb, rgb01)
                loss = (
                    criterion(out["main"].squeeze(-1), y)
                    + 0.2 * criterion(out["clip"].squeeze(-1), y)
                    + 0.2 * criterion(out["freq"].squeeze(-1), y)
                )
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += float(loss.item()) * y.size(0)
            n_seen += y.size(0)

        scheduler.step()
        _, va_probs, va_y, _, va_alpha = predict_e9_loader(model, val_loader, dev, clip_encoder=clip_encoder)
        va_auc = float(roc_auc_score(va_y, va_probs))
        tau_val = find_optimal_threshold(va_y, va_probs)
        print(
            f"[{exp_id}/{variant}/s{seed}] Ep {epoch}/{epochs} loss={running_loss/max(1,n_seen):.4f} "
            f"val_auc={va_auc:.5f} tau_val={tau_val:.4f} alpha={va_alpha.mean():.3f}+-{va_alpha.std():.3f}",
            flush=True,
        )
        if va_auc > best_val_auc + 1e-5:
            best_val_auc, best_tau_val, best_epoch, no_imp = va_auc, tau_val, epoch, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "variant": variant,
                    "exp_id": exp_id,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_auc": best_val_auc,
                    "tau_val": best_tau_val,
                },
                ckpt_path,
            )
        else:
            no_imp += 1
            if no_imp >= 3:
                break

    best_ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    te_logits, te_probs, te_y, te_g, te_alpha = predict_e9_loader(model, test_loader, dev, clip_encoder=clip_encoder)
    metrics = evaluate_predictions(
        te_y, te_probs, tau_val=best_tau_val, n_bootstrap=int(cfg["project"]["bootstrap_samples"]), seed=seed
    )
    preds_path = save_predictions_npz(
        drive_project_dir=out_dir, exp_id=exp_id, model_name=variant, seed=seed,
        probs=te_probs, logits=te_logits, labels=te_y, generators=te_g,
        extra={"alpha": te_alpha},
    )
    append_metrics_row(
        out_dir,
        {
            "exp_id": exp_id,
            "model": variant,
            "seed": seed,
            "split": "test",
            "best_epoch": best_epoch,
            "best_val_auc": round(best_val_auc, 6),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "alpha_mean": round(float(te_alpha.mean()), 6),
            "alpha_std": round(float(te_alpha.std()), 6),
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "checkpoint_path": str(ckpt_path),
            "preds_path": str(preds_path),
        },
    )
    return {"checkpoint_path": str(ckpt_path), "preds_path": str(preds_path), "metrics": metrics}


def _load_e9_models(
    ckpt_dir: Path, variants: List[str], seed: int, dev: torch.device
) -> Tuple[List[Dict[str, Any]], nn.Module, Any]:
    """Load saved E9 checkpoints + Frozen CLIP ViT-L/14 encoder once on GPU."""
    import open_clip

    models: List[Dict[str, Any]] = []
    for variant in variants:
        p = ckpt_dir / f"E9_{variant}_{seed}.pt"
        if not p.is_file():
            print(f"[E9/eval] Warning: checkpoint not found, skipping {p}", flush=True)
            continue
        ckpt = torch.load(p, map_location=dev, weights_only=False)
        model = SpectrumGatedCLIPDCTHybrid(variant=variant, image_size=224).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        models.append(
            {
                "model": model,
                "variant": variant,
                "seed": int(ckpt.get("seed", seed)),
                "tau_val": float(ckpt.get("tau_val", 0.5)),
            }
        )

    clip_encoder, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai"
    )
    clip_encoder = clip_encoder.to(dev)
    clip_encoder.eval()
    for p in clip_encoder.parameters():
        p.requires_grad = False
    return models, clip_encoder, clip_preprocess


@torch.no_grad()
def _eval_e9_models_single_pass(
    loader: DataLoader,
    e9_models: List[Dict[str, Any]],
    clip_encoder: nn.Module,
    dev: torch.device,
    desc: str,
) -> Tuple[Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, float]], np.ndarray, np.ndarray]:
    """Single-pass evaluation of all E9 models sharing ONE Frozen CLIP forward pass per batch."""
    amp_enabled, amp_dtype, _ = get_amp_config(dev)
    logits_map: Dict[Tuple[str, int], List[np.ndarray]] = {
        (m["variant"], m["seed"]): [] for m in e9_models
    }
    alphas_map: Dict[Tuple[str, int], List[np.ndarray]] = {
        (m["variant"], m["seed"]): [] for m in e9_models
    }
    labels_all: List[np.ndarray] = []
    gens_all: List[str] = []

    for batch in tqdm(loader, desc=desc, unit="batch", leave=False):
        rgb01 = batch["rgb01"].to(dev, non_blocking=True)
        clip_emb = _encode_clip_live(clip_encoder, batch["clip_img"], dev, amp_enabled, amp_dtype)

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            for m in e9_models:
                key = (m["variant"], m["seed"])
                out = m["model"](clip_emb, rgb01)
                logits_map[key].append(out["main"].squeeze(-1).float().cpu().numpy())
                alphas_map[key].append(out["alpha"].squeeze(-1).float().cpu().numpy())

        labels_all.append(batch["label"].numpy().astype(np.int64))
        gens_all.extend(batch["generator"])

    y_true = np.concatenate(labels_all, axis=0)
    gens = np.asarray(gens_all, dtype=str)

    outputs: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for m in e9_models:
        key = (m["variant"], m["seed"])
        logits = np.concatenate(logits_map[key], axis=0)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        alphas = np.concatenate(alphas_map[key], axis=0)
        outputs[key] = (logits, probs, alphas, m["tau_val"])
    return outputs, y_true, gens


def plot_e9_gate_alpha_vs_distortion(e9_e4_df: pd.DataFrame, save_path: Path) -> None:
    """2x4 publication plot: Top row = ROC-AUC vs severity; Bottom row = Learned Gate alpha(x) +- std."""
    families = [
        ("jpeg", "JPEG Quality (higher = cleaner)", True),
        ("resize", "Down-Up Scale (higher = cleaner)", True),
        ("blur", "Gaussian Blur Sigma", False),
        ("noise", "Gaussian Noise Std", False),
    ]
    colors = {"e9_a": "#636EFA", "e9_b": "#EF553B", "e9_full": "#00CC96"}
    labels = {
        "e9_a": "E9-a (CLIP+Gray DCT, static)",
        "e9_b": "E9-b (CLIP+YCbCr DCT+Gate)",
        "e9_full": "E9-full (+Forensic Debiasing)",
    }

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), sharex="col")
    variants = [v for v in ["e9_a", "e9_b", "e9_full"] if v in set(e9_e4_df["model"])]

    for col, (fam, xlabel, invert_x) in enumerate(families):
        ax_auc = axes[0, col]
        ax_alp = axes[1, col]
        sub_fam = e9_e4_df[e9_e4_df["distortion_family"] == fam]

        for v in variants:
            sub_v = sub_fam[sub_fam["model"] == v].sort_values("distortion_param")
            if sub_v.empty:
                continue
            x = sub_v["distortion_param"].to_numpy(dtype=float)
            auc = sub_v["roc_auc"].to_numpy(dtype=float)
            alp = sub_v["alpha_mean"].to_numpy(dtype=float)
            alp_std = sub_v["alpha_std"].to_numpy(dtype=float)
            ls = "--" if v == "e9_a" else "-"

            ax_auc.plot(x, auc, marker="o", linestyle=ls, color=colors[v], linewidth=2.0, label=labels[v])
            ax_alp.plot(x, alp, marker="s", linestyle=ls, color=colors[v], linewidth=2.0, label=labels[v])
            if v != "e9_a":
                ax_alp.fill_between(x, np.clip(alp - alp_std, 0.0, 1.0), np.clip(alp + alp_std, 0.0, 1.0), color=colors[v], alpha=0.18)

            # Plot clean baseline reference as horizontal dotted tick
            clean_row = e9_e4_df[(e9_e4_df["model"] == v) & (e9_e4_df["distortion_family"] == "clean")]
            if not clean_row.empty:
                ax_auc.axhline(float(clean_row["roc_auc"].iloc[0]), color=colors[v], linestyle=":", alpha=0.45, linewidth=1.2)
                ax_alp.axhline(float(clean_row["alpha_mean"].iloc[0]), color=colors[v], linestyle=":", alpha=0.45, linewidth=1.2)

        if invert_x:
            ax_auc.invert_xaxis()
        ax_auc.set_title(fam.upper(), fontsize=12, fontweight="bold")
        ax_auc.set_ylim(0.45, 1.01)
        ax_auc.grid(True, alpha=0.3)
        ax_alp.set_ylim(-0.02, 1.02)
        ax_alp.set_xlabel(xlabel, fontsize=10)
        ax_alp.grid(True, alpha=0.3)
        if col == 0:
            ax_auc.set_ylabel("ROC-AUC (higher = better)", fontsize=10, fontweight="bold")
            ax_alp.set_ylabel("Gate alpha(x) (1=DCT, 0=CLIP)", fontsize=10, fontweight="bold")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=len(variants), frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("E9 Spectrum-Gated CLIP+YCbCr-DCT: Robustness & Adaptive Gate alpha(x) Across E4 Distortions", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def eval_e9_on_e4_and_e6(
    meta_df: pd.DataFrame,
    cfg: Dict[str, Any],
    variants: List[str],
    seed: int = 42,
    batch_size: int = 256,
    num_workers: int = 4,
    png_root: str = "/content/dff_png",
    only: str = "all",
) -> None:
    """Single-pass E4 (13 distortions + gate alpha plot) and E6 (Kaggle 140k + OpenFake + Real-vs-Real FPR) for E9."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(out_dir)
    n_boot = int(cfg["project"]["bootstrap_samples"])

    e9_models, clip_encoder, clip_preprocess = _load_e9_models(dirs["checkpoints"], variants, seed, dev)
    if not e9_models:
        raise RuntimeError(f"No E9 checkpoints found in {dirs['checkpoints']} for variants={variants}, seed={seed}")
    print(f"[E9/eval] Loaded {[m['variant'] for m in e9_models]} + Frozen CLIP ViT-L/14 on {dev}", flush=True)

    if only in ("all", "e4"):
        print("\n=== E9 -> E4: Fixed 13-Condition Distortion Grid + Gate alpha(x) ===", flush=True)
        test_df = meta_df[meta_df["split"] == "test"].reset_index(drop=True)
        e4_rows: List[Dict[str, Any]] = []

        for family, dist_name, param in DISTORTION_GRID:
            ds = E9Dataset(
                test_df,
                png_root_override=png_root,
                cached_clip_embs=None,
                clip_preprocess=clip_preprocess,
                distortion=(family, param),
            )
            loader = DataLoader(
                ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda")
            )
            outputs, y_true, gens = _eval_e9_models_single_pass(
                loader, e9_models, clip_encoder, dev, desc=f"[E9/E4] {dist_name}"
            )
            for (var, s), (logits, probs, alphas, tau_val) in outputs.items():
                metrics = evaluate_predictions(y_true, probs, tau_val=tau_val, n_bootstrap=n_boot, seed=s)
                preds_path = save_predictions_npz(
                    drive_project_dir=out_dir,
                    exp_id="E9_E4",
                    model_name=f"{var}_{dist_name}",
                    seed=s,
                    probs=probs,
                    logits=logits,
                    labels=y_true,
                    generators=gens,
                    extra={"alpha": alphas},
                )
                row = {
                    "exp_id": "E9_E4",
                    "model": var,
                    "seed": s,
                    "split": f"test_{dist_name}",
                    "distortion_family": family,
                    "distortion_name": dist_name,
                    "distortion_param": param,
                    "alpha_mean": round(float(alphas.mean()), 6),
                    "alpha_std": round(float(alphas.std()), 6),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                    "preds_path": str(preds_path),
                }
                append_metrics_row(out_dir, row)
                e4_rows.append(row)

            summary_str = ", ".join(
                f"{r['model']}=AUC:{r['roc_auc']:.4f}/a:{r['alpha_mean']:.3f}+-{r['alpha_std']:.3f}"
                for r in e4_rows[-len(outputs) :]
            )
            print(f"  [E9/E4/{dist_name}] {summary_str}", flush=True)

        e4_df = pd.DataFrame(e4_rows)
        e4_csv = dirs["eda"] / "e9_distortion_results.csv"
        e4_df.to_csv(e4_csv, index=False)
        plot_e9_gate_alpha_vs_distortion(e4_df, dirs["eda"] / "e9_gate_alpha_vs_distortion.png")
        print(f"[E9/E4] Complete! Saved {len(e4_df)} rows -> {e4_csv}", flush=True)

    if only in ("all", "e6"):
        print("\n=== E9 -> E6: Cross-Dataset (OpenFake + Kaggle 140k) + Real-vs-Real FPR ===", flush=True)
        # 1. Stream OpenFake FIRST while RAM is free
        of_df, discard_log = prepare_openfake_face_slice(
            cfg, out_png_dir=Path(cfg["paths"]["openfake_dir"])
        )
        gc.collect()
        # 2. Download Kaggle 140k (20k stratified)
        k140_df = prepare_kaggle_140k_eval_df(cfg, seed=42)
        gc.collect()

        e6_rows: List[Dict[str, Any]] = []
        for tag_ds, df_ds, resize_flag in [
            ("kaggle_140k", k140_df, True),
            ("openfake_core_test", of_df, False),
        ]:
            ds = E9Dataset(
                df_ds,
                png_root_override=None,
                cached_clip_embs=None,
                clip_preprocess=clip_preprocess,
                resize_224=resize_flag,
            )
            loader = DataLoader(
                ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda")
            )
            outputs, y_true, gens = _eval_e9_models_single_pass(
                loader, e9_models, clip_encoder, dev, desc=f"[E9/E6] {tag_ds}"
            )
            for (var, s), (logits, probs, alphas, tau_val) in outputs.items():
                metrics = evaluate_predictions(y_true, probs, tau_val=tau_val, n_bootstrap=n_boot, seed=s)
                real_fpr = float(np.mean(probs[y_true == 0] >= tau_val))
                metrics["real_vs_real_fpr_at_tau_val"] = real_fpr
                preds_path = save_predictions_npz(
                    drive_project_dir=out_dir,
                    exp_id="E9_E6",
                    model_name=f"{tag_ds}_{var}",
                    seed=s,
                    probs=probs,
                    logits=logits,
                    labels=y_true,
                    generators=gens,
                    extra={"alpha": alphas},
                )
                row = {
                    "exp_id": "E9_E6",
                    "model": var,
                    "seed": s,
                    "split": tag_ds,
                    "alpha_mean": round(float(alphas.mean()), 6),
                    "alpha_std": round(float(alphas.std()), 6),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                    "preds_path": str(preds_path),
                }
                append_metrics_row(out_dir, row)
                e6_rows.append(row)
                print(
                    f"  [E9/E6/{tag_ds}] {var:8s} s{s}: AUC={row['roc_auc']:.4f} EER={row['eer']:.4f} "
                    f"Real-FPR@tau_val={real_fpr:.4f} alpha={row['alpha_mean']:.3f}+-{row['alpha_std']:.3f}",
                    flush=True,
                )

        e6_df = pd.DataFrame(e6_rows)
        e6_csv = dirs["eda"] / "e9_cross_dataset_results.csv"
        e6_df.to_csv(e6_csv, index=False)
        print(f"[E9/E6] Complete! Saved {len(e6_df)} rows -> {e6_csv}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E9 Novelty training & evaluation")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--png-root", default="/content/dff_png")
    parser.add_argument("--mode", choices=["train", "eval_e4", "eval_e6", "eval_e4_e6"], default="train")
    parser.add_argument("--variant", choices=["e9_a", "e9_b", "e9_full"], default="e9_full")
    parser.add_argument("--variants", default="e9_a,e9_b,e9_full", help="Comma-separated variants for eval modes")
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

    if args.mode == "train":
        train_e9_variant(
            meta_df=meta_df,
            cfg=cfg,
            variant=args.variant,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            png_root=args.png_root,
            clip_cache_path=out_dir / "preds" / "clip_vit_l14_dff_embeddings.npz",
        )
    else:
        only_map = {"eval_e4": "e4", "eval_e6": "e6", "eval_e4_e6": "all"}
        var_list = [v.strip() for v in args.variants.split(",") if v.strip()]
        eval_e9_on_e4_and_e6(
            meta_df=meta_df,
            cfg=cfg,
            variants=var_list,
            seed=args.seed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            png_root=args.png_root,
            only=only_map[args.mode],
        )


if __name__ == "__main__":
    main()
