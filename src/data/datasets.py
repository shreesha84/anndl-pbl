"""Step 4: Dataloaders, 3 Strictly Isolated Normalizations & Single Imbalance Control."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import albumentations as A
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# ITU-R BT.601 luminance weights for un-normalized [0, 1] RGB -> 1-channel grayscale
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32).reshape(3, 1, 1)


def build_albumentations_transform(
    is_train: bool,
    distortion_aug: bool = False,
    image_size: int = 224,
) -> Optional[A.Compose]:
    """Build Albumentations pipeline operating on uint8 RGB (H, W, 3) images.

    * Standard runs (E1, E2, E3, E7): HorizontalFlip(p=0.5) + mild ColorJitter.
    * Distortion-augmented run (E5): adds on-the-fly JPEG (30-95), Gaussian blur,
      Gaussian noise, and random down-up resize.
    * Val/Test: no stochastic augmentations (deterministic resize only if needed).
    """
    if not is_train:
        return None

    ops = [
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.5),
    ]
    if distortion_aug:
        ops.extend(
            [
                A.ImageCompression(quality_range=(30, 95), p=0.5),
                A.GaussianBlur(blur_limit=(3, 7), sigma_limit=(0.5, 2.0), p=0.35),
                A.GaussNoise(std_range=(0.01, 0.05), p=0.35),
                A.Downscale(scale_range=(0.25, 0.75), p=0.35),
            ]
        )
    return A.Compose(ops)


def rgb_uint8_to_imagenet_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Normalization 1: ImageNet mean/std for Spatial CNNs -> float32 (3, H, W)."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normed)


def rgb_uint8_to_dct_gray_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Normalization 2: Un-normalized [0, 1] 1-channel grayscale luminance for 2D DCT.

    CRITICAL: Never pass ImageNet-normalized tensors into the 2D DCT branch.
    """
    arr = rgb_uint8.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    gray = np.sum(chw * LUMA_WEIGHTS, axis=0, keepdims=True)
    gray = np.clip(gray, 0.0, 1.0)
    return torch.from_numpy(gray)


class DeepfakeImageDataset(Dataset):
    """Dataset supporting spatial-only, freq-only, dual-branch, and CLIP modes.

    Guarantees branch-specific normalization isolation:
      * mode="spatial": returns ImageNet-normalized RGB (3, 224, 224)
      * mode="freq":    returns un-normalized [0, 1] grayscale (1, 224, 224)
      * mode="dual":    returns BOTH from the exact same augmented uint8 RGB image
      * mode="clip":    applies `open_clip`'s native `preprocess` directly to PIL RGB
    """

    def __init__(
        self,
        df: pd.DataFrame,
        mode: str = "spatial",
        transform: Optional[A.Compose] = None,
        clip_preprocess: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        png_root_override: Optional[str | Path] = None,
    ) -> None:
        if mode not in ("spatial", "freq", "dual", "clip"):
            raise ValueError(f"Unsupported dataset mode: {mode}")
        if mode == "clip" and clip_preprocess is None:
            raise ValueError("mode='clip' requires open_clip's native `clip_preprocess`.")

        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.transform = transform
        self.clip_preprocess = clip_preprocess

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
        path = self.paths[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        generator = self.generators[idx]

        with Image.open(path) as im:
            pil_rgb = im.convert("RGB")
            if self.mode == "clip":
                assert self.clip_preprocess is not None
                clip_tensor = self.clip_preprocess(pil_rgb)
                return {"clip": clip_tensor, "label": label, "generator": generator}
            rgb_uint8 = np.asarray(pil_rgb, dtype=np.uint8)

        if self.transform is not None:
            rgb_uint8 = self.transform(image=rgb_uint8)["image"]

        item: Dict[str, Any] = {"label": label, "generator": generator}
        if self.mode in ("spatial", "dual"):
            item["rgb"] = rgb_uint8_to_imagenet_tensor(rgb_uint8)
        if self.mode in ("freq", "dual"):
            item["gray"] = rgb_uint8_to_dct_gray_tensor(rgb_uint8)
        return item


def compute_imbalance_controls(
    train_labels: np.ndarray,
    strategy: str,
) -> Tuple[Optional[WeightedRandomSampler], Optional[torch.Tensor]]:
    """Enforce the strict single-imbalance-correction rule (Section 4 & Section 8).

    Returns `(sampler, pos_weight)` where EXACTLY ONE is non-None.
    * `pos_weight = n_neg / n_pos` for `BCEWithLogitsLoss` (reals=0, fakes=1).
    * `WeightedRandomSampler` inversely weights class frequencies.
    """
    if strategy not in ("pos_weight", "weighted_sampler"):
        raise ValueError(
            f"Invalid imbalance strategy '{strategy}'. Must be 'pos_weight' or 'weighted_sampler'."
        )

    labels_int = np.asarray(train_labels, dtype=np.int64)
    n_neg = int((labels_int == 0).sum())
    n_pos = int((labels_int == 1).sum())
    if n_neg == 0 or n_pos == 0:
        raise ValueError(f"Both classes must be present in train set (n_neg={n_neg}, n_pos={n_pos}).")

    if strategy == "pos_weight":
        pos_weight = torch.tensor([n_neg / float(n_pos)], dtype=torch.float32)
        return None, pos_weight

    # strategy == "weighted_sampler"
    class_weights = {0: 1.0 / n_neg, 1: 1.0 / n_pos}
    sample_weights = torch.tensor(
        [class_weights[int(y)] for y in labels_int], dtype=torch.double
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(labels_int), replacement=True
    )
    return sampler, None


def build_dataloader(
    dataset: DeepfakeImageDataset,
    batch_size: int,
    is_train: bool,
    num_workers: int = 4,
    sampler: Optional[WeightedRandomSampler] = None,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a DataLoader guaranteeing `shuffle` and `sampler` are never combined."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(is_train and sampler is None),
        sampler=sampler if is_train else None,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
