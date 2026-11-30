"""End-to-end training script for fake vs. real image detection.

Example usage (run when ready):
    python -m src.train --download --train-per-class 1000 --val-per-class 250 --epochs 15
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from src.config import DEFAULT_KAGGLE_DATASET, DEFAULT_KAGGLE_USERNAME, TrainConfig
from src.dataset import create_dataloaders
from src.download_subset import download_subset
from src.model import SUPPORTED_BACKBONES, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(
    y_true: list[int],
    y_prob: list[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
) -> dict[str, float]:
    model.train()
    running_loss = 0.0
    all_targets: list[int] = []
    all_probs: list[float] = []

    amp_enabled = use_amp and device.type == "cuda"
    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)

    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets_float = targets.float().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=autocast_device, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets_float)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        probs = torch.sigmoid(logits.detach()).cpu().tolist()
        all_probs.extend(probs)
        all_targets.extend(targets.tolist())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    metrics = compute_metrics(all_targets, all_probs)
    metrics["loss"] = running_loss / max(1, len(loader.dataset))
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
) -> dict[str, float]:
    model.eval()
    running_loss = 0.0
    all_targets: list[int] = []
    all_probs: list[float] = []

    amp_enabled = use_amp and device.type == "cuda"
    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [val]  ", leave=False)

    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets_float = targets.float().to(device, non_blocking=True)

        with torch.amp.autocast(device_type=autocast_device, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets_float)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        probs = torch.sigmoid(logits).cpu().tolist()
        all_probs.extend(probs)
        all_targets.extend(targets.tolist())

    metrics = compute_metrics(all_targets, all_probs)
    metrics["loss"] = running_loss / max(1, len(loader.dataset))
    return metrics


def train(cfg: TrainConfig, should_download: bool = False) -> Path:
    set_seed(cfg.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_dir = cfg.data_dir / "train"
    if should_download or not train_dir.exists():
        download_subset(
            output_dir=cfg.data_dir,
            dataset_slug=cfg.dataset_slug,
            kaggle_username=cfg.kaggle_username,
            train_per_class=cfg.train_per_class,
            val_per_class=cfg.val_per_class,
            seed=cfg.seed,
            max_workers=cfg.download_workers,
        )

    train_loader, val_loader, class_to_idx = create_dataloaders(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    print(
        f"Loaded dataset from {cfg.data_dir}: "
        f"{len(train_loader.dataset)} train, {len(val_loader.dataset)} val | "
        f"classes={class_to_idx}"
    )

    model = build_model(
        backbone=cfg.backbone,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(
        device="cuda", enabled=(cfg.use_amp and device.type == "cuda")
    )

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = cfg.checkpoint_dir / "best_model.pt"
    history_path = cfg.checkpoint_dir / "history.json"

    # Configure optimizer & scheduler for Stage 1 (frozen head warmup) or full training
    if cfg.freeze_epochs > 0:
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.head_lr,
            weight_decay=cfg.weight_decay,
        )
        scheduler = None
        print(f"Stage 1: Training classifier head for {cfg.freeze_epochs} epoch(s)...")
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs)
        )

    best_score = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        # Transition to Stage 2: unfreeze full network
        if cfg.freeze_epochs > 0 and epoch == cfg.freeze_epochs + 1:
            print("Stage 2: Unfreezing backbone for full end-to-end fine-tuning...")
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
            )
            remaining = max(1, cfg.epochs - cfg.freeze_epochs)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining
            )

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=cfg.use_amp,
            epoch=epoch,
            total_epochs=cfg.epochs,
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=cfg.use_amp,
            epoch=epoch,
            total_epochs=cfg.epochs,
        )

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} (lr={current_lr:.2e}) | "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} "
            f"f1={train_metrics['f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} "
            f"f1={val_metrics['f1']:.4f} auc={val_metrics['roc_auc']:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train": train_metrics,
                "val": val_metrics,
            }
        )

        # Track best model by validation ROC-AUC (fallback to F1 if AUC is NaN)
        score = val_metrics["roc_auc"]
        if np.isnan(score):
            score = val_metrics["f1"]

        if score > best_score:
            best_score = score
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": cfg.backbone,
                    "image_size": cfg.image_size,
                    "dropout": cfg.dropout,
                    "class_to_idx": class_to_idx,
                    "idx_to_class": idx_to_class,
                    "val_metrics": val_metrics,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {best_ckpt_path} (score={score:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                print(
                    f"Early stopping triggered after {cfg.patience} epochs without improvement."
                )
                break

    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training complete. Best checkpoint: {best_ckpt_path}")
    return best_ckpt_path


def parse_args() -> tuple[TrainConfig, bool]:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train a neural network to detect fake (AI-generated) vs. real images."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download a balanced subset from Kaggle before training.",
    )
    parser.add_argument("--dataset", default=DEFAULT_KAGGLE_DATASET)
    parser.add_argument("--username", default=DEFAULT_KAGGLE_USERNAME)
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.checkpoint_dir)
    parser.add_argument("--train-per-class", type=int, default=defaults.train_per_class)
    parser.add_argument("--val-per-class", type=int, default=defaults.val_per_class)
    parser.add_argument("--download-workers", type=int, default=defaults.download_workers)
    parser.add_argument(
        "--backbone",
        choices=SUPPORTED_BACKBONES,
        default=defaults.backbone,
    )
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--freeze-epochs", type=int, default=defaults.freeze_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--head-lr", type=float, default=defaults.head_lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--no-amp", action="store_true")

    args = parser.parse_args()
    cfg = TrainConfig(
        dataset_slug=args.dataset,
        kaggle_username=args.username,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        download_workers=args.download_workers,
        backbone=args.backbone,
        image_size=args.image_size,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
        epochs=args.epochs,
        freeze_epochs=args.freeze_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        use_amp=not args.no_amp,
    )
    return cfg, args.download


if __name__ == "__main__":
    config, download_flag = parse_args()
    train(config, should_download=download_flag)
