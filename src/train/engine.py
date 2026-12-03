"""Unified AMP CNN training & evaluation engine (Sections 4, 5, 6, 8)."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import (
    DeepfakeImageDataset,
    build_albumentations_transform,
    build_dataloader,
    compute_imbalance_controls,
)
from src.eval.metrics import evaluate_predictions, find_optimal_threshold
from src.models.baselines import build_efficientnet_b0, build_resnet50
from src.models.dual_branch import DualBranchDCTDetector, FreqOnlyDCTDetector
from src.persistence import append_metrics_row, ensure_project_dirs, save_predictions_npz


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_config(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    """Select hardware-native AMP precision per Section 5.1:
    bfloat16 on Ampere/Ada/Hopper (A100/L4, cc >= 8.0), float16 + GradScaler on T4 (cc 7.5).
    """
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return True, torch.bfloat16, False
    return True, torch.float16, True


def build_model_and_mode(
    arch: str,
    pretrained: bool = True,
    image_size: int = 224,
    use_aux: bool = True,
) -> Tuple[nn.Module, str]:
    """Instantiate a CNN architecture and return `(model, dataset_mode)`."""
    if arch == "efficientnet_b0":
        return build_efficientnet_b0(pretrained=pretrained), "spatial"
    if arch == "resnet50":
        return build_resnet50(pretrained=pretrained), "spatial"
    if arch == "dual_branch":
        return (
            DualBranchDCTDetector(
                pretrained=pretrained, image_size=image_size, use_aux=use_aux
            ),
            "dual",
        )
    if arch == "freq_only":
        return FreqOnlyDCTDetector(image_size=image_size), "freq"
    raise ValueError(f"Unknown architecture: {arch}")


def _forward_batch(
    model: nn.Module, batch: Dict[str, Any], mode: str, device: torch.device
) -> Dict[str, torch.Tensor]:
    if mode == "spatial":
        return model(batch["rgb"].to(device, non_blocking=True))
    if mode == "freq":
        return model(batch["gray"].to(device, non_blocking=True))
    if mode == "dual":
        return model(
            batch["rgb"].to(device, non_blocking=True),
            batch["gray"].to(device, non_blocking=True),
        )
    raise ValueError(f"Unsupported CNN forward mode: {mode}")


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    mode: str,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run strict eval-mode inference (`model.eval()` + `@torch.no_grad()`)."""
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(device)

    all_logits = []
    all_labels = []
    all_gens = []

    for batch in loader:
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            out = _forward_batch(model, batch, mode, device)
            logits = out["main"].squeeze(-1)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(batch["label"].numpy().astype(np.int64))
        all_gens.extend(batch["generator"])

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -60.0, 60.0)))
    labels_np = np.concatenate(all_labels, axis=0)
    gens_np = np.asarray(all_gens, dtype=str)
    return logits_np, probs_np, labels_np, gens_np


def train_cnn_experiment(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
    exp_id: str,
    arch: str,
    seed: int = 42,
    model_tag: Optional[str] = None,
    epochs: int = 8,
    batch_size: int = 128,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    aux_weight: float = 0.2,
    use_aux: bool = True,
    distortion_aug: bool = False,
    patience: int = 3,
    num_workers: int = 4,
    pretrained: bool = True,
    png_root_override: Optional[str | Path] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a CNN model, early-stop on val AUC, evaluate test, and persist artifacts."""
    set_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled, amp_dtype, use_scaler = get_amp_config(dev)
    tag = model_tag or arch

    drive_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(drive_dir)
    ckpt_path = dirs["checkpoints"] / f"{exp_id}_{tag}_{seed}.pt"

    # Build model & branch-specific dataloaders
    img_size = int(cfg["preprocessing"]["image_size"])
    model, mode = build_model_and_mode(
        arch=arch, pretrained=pretrained, image_size=img_size, use_aux=use_aux
    )
    model = model.to(dev)

    train_tf = build_albumentations_transform(
        is_train=True, distortion_aug=distortion_aug, image_size=img_size
    )
    train_ds = DeepfakeImageDataset(
        train_df, mode=mode, transform=train_tf, png_root_override=png_root_override
    )
    val_ds = DeepfakeImageDataset(
        val_df, mode=mode, transform=None, png_root_override=png_root_override
    )
    test_ds = DeepfakeImageDataset(
        test_df, mode=mode, transform=None, png_root_override=png_root_override
    )

    # Strict single imbalance control (Section 4 & Section 8)
    strategy = cfg["imbalance"]["cnn_strategy"]
    sampler, pos_weight = compute_imbalance_controls(train_ds.labels, strategy=strategy)
    assert (sampler is None) ^ (pos_weight is None), (
        "Exactly ONE imbalance control (sampler XOR pos_weight) must be active!"
    )

    train_loader = build_dataloader(
        train_ds, batch_size=batch_size, is_train=True, num_workers=num_workers, sampler=sampler
    )
    val_loader = build_dataloader(
        val_ds, batch_size=batch_size, is_train=False, num_workers=num_workers
    )
    test_loader = build_dataloader(
        test_ds, batch_size=batch_size, is_train=False, num_workers=num_workers
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(dev) if pos_weight is not None else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_auc = -1.0
    best_tau_val = 0.5
    best_epoch = 0
    epochs_no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in tqdm(
            train_loader,
            desc=f"[{exp_id}/{tag}/s{seed}] Ep {epoch}/{epochs}",
            leave=False,
        ):
            y = batch["label"].to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                out = _forward_batch(model, batch, mode, dev)
                loss = criterion(out["main"].squeeze(-1), y)
                if "spatial" in out and "freq" in out:
                    loss = (
                        loss
                        + aux_weight * criterion(out["spatial"].squeeze(-1), y)
                        + aux_weight * criterion(out["freq"].squeeze(-1), y)
                    )

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = y.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)

        # Validation pass (strict eval + no_grad)
        _, val_probs, val_labels, _ = predict_loader(model, val_loader, mode, dev)
        val_auc = float(roc_auc_score(val_labels, val_probs))
        tau_val = find_optimal_threshold(val_labels, val_probs)
        print(
            f"[{exp_id}/{tag}/s{seed}] Ep {epoch}/{epochs} "
            f"train_loss={train_loss:.4f} val_auc={val_auc:.5f} tau_val={tau_val:.4f}",
            flush=True,
        )

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_tau_val = tau_val
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch,
                    "use_aux": use_aux,
                    "exp_id": exp_id,
                    "model_tag": tag,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_auc": best_val_auc,
                    "tau_val": best_tau_val,
                    "imbalance_strategy": strategy,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"[{exp_id}/{tag}/s{seed}] Early stopping at epoch {epoch} "
                    f"(best ep={best_epoch}, val_auc={best_val_auc:.5f})",
                    flush=True,
                )
                break

    # Reload best checkpoint and evaluate test set
    best_ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_logits, test_probs, test_labels, test_gens = predict_loader(
        model, test_loader, mode, dev
    )

    n_boot = int(cfg["project"]["bootstrap_samples"])
    ci_level = float(cfg["project"]["bootstrap_ci"])
    metrics = evaluate_predictions(
        test_labels,
        test_probs,
        tau_val=best_tau_val,
        n_bootstrap=n_boot,
        ci=ci_level,
        seed=seed,
    )
    elapsed_sec = round(time.perf_counter() - t_start, 2)

    preds_path = save_predictions_npz(
        drive_project_dir=drive_dir,
        exp_id=exp_id,
        model_name=tag,
        seed=seed,
        probs=test_probs,
        logits=test_logits,
        labels=test_labels,
        generators=test_gens,
    )
    append_metrics_row(
        drive_project_dir=drive_dir,
        row={
            "exp_id": exp_id,
            "model": tag,
            "seed": seed,
            "split": "test",
            "best_epoch": best_epoch,
            "best_val_auc": round(best_val_auc, 6),
            "elapsed_sec": elapsed_sec,
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "checkpoint_path": str(ckpt_path),
            "preds_path": str(preds_path),
        },
    )

    return {
        "exp_id": exp_id,
        "model": tag,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "elapsed_sec": elapsed_sec,
        "metrics": metrics,
        "checkpoint_path": str(ckpt_path),
        "preds_path": str(preds_path),
    }
