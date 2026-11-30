"""PyTorch Dataset and DataLoader utilities for fake vs. real image classification."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Prevent crashes on slightly truncated JPEG/PNG files
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rgb_loader(path: str) -> Image.Image:
    """Safely load an image from disk and convert it to 3-channel RGB."""
    with Image.open(path) as img:
        return img.convert("RGB")


def get_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return ``(train_transform, eval_transform)``."""
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    resize_dim = int(image_size * 256 / 224)
    eval_transform = transforms.Compose(
        [
            transforms.Resize(resize_dim),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


def create_dataloaders(
    data_dir: Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    """Build training and validation DataLoaders from ``<data_dir>/{train,val}/{fake,real}``.

    Returns:
        ``(train_loader, val_loader, class_to_idx)``
    """
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected '{train_dir}' and '{val_dir}' directories. "
            f"Run src/download_subset.py or pass --download to src/train.py first."
        )

    train_tf, eval_tf = get_transforms(image_size=image_size)

    train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=train_tf,
        loader=rgb_loader,
    )
    val_dataset = datasets.ImageFolder(
        root=str(val_dir),
        transform=eval_tf,
        loader=rgb_loader,
    )

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError(
            f"Class mapping mismatch between train {train_dataset.class_to_idx} "
            f"and val {val_dataset.class_to_idx}."
        )

    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=False,
    )

    return train_loader, val_loader, train_dataset.class_to_idx
