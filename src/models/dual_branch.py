"""Section 5.2 Position-Preserving 2D DCT Dual-Branch CNN (~4.9M Parameters)."""

from __future__ import annotations

import math
from typing import Dict

import timm
import torch
import torch.nn as nn


def _make_ortho_dct_matrix(n: int) -> torch.Tensor:
    """Construct the exact `n x n` orthonormal 1D DCT-II transform matrix `C`.

    For any 2D spatial signal `X` of shape `(..., n, n)`,
    `Y = C @ X @ C.T` is mathematically identical to `scipy.fft.dctn(X, type=2, norm='ortho')`
    and `torch_dct.dct_2d(X, norm='ortho')`.
    """
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    c = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    c[0, :] *= math.sqrt(1.0 / n)
    c[1:, :] *= math.sqrt(2.0 / n)
    return c.to(torch.float32)


class OrthoDCT2DLogNorm(nn.Module):
    """Exact orthonormal 2D DCT-II -> log(|X| + 1e-6) -> per-sample z-score norm.

    Runs in float32 even under bfloat16/float16 AMP to preserve log-spectrum precision.
    """

    def __init__(self, size: int = 224, eps: float = 1e-6) -> None:
        super().__init__()
        self.size = size
        self.eps = eps
        self.register_buffer("dct_mat", _make_ortho_dct_matrix(size), persistent=False)

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        # gray: (B, 1, H, W) un-normalized luminance strictly in [0, 1]
        in_dtype = gray.dtype
        x = gray.to(torch.float32)
        c = self.dct_mat.to(dtype=torch.float32, device=x.device)
        # Y = C @ X @ C^T along the last two spatial dimensions
        y = torch.matmul(torch.matmul(c, x), c.t())
        log_mag = torch.log(torch.abs(y) + self.eps)
        mean = log_mag.mean(dim=(-2, -1), keepdim=True)
        std = log_mag.std(dim=(-2, -1), keepdim=True, unbiased=False)
        normed = (log_mag - mean) / (std + self.eps)
        return normed.to(in_dtype)


class FrequencyDCTBranch(nn.Module):
    """Position-Preserving 2D DCT Conv Encoder -> 256-dim frequency embedding."""

    def __init__(self, image_size: int = 224) -> None:
        super().__init__()
        self.dct_transform = OrthoDCT2DLogNorm(size=image_size, eps=1e-6)

        # 4 strided conv blocks: 224 -> 112 -> 56 -> 28 -> 14
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Position-preserving pooling: preserves 4x4 = 16 low/mid/high frequency regions
        self.pos_pool = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(inplace=True),
        )

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        spec = self.dct_transform(gray)
        feat = self.encoder(spec)
        return self.pos_pool(feat)  # (B, 256)


class FreqOnlyDCTDetector(nn.Module):
    """Frequency-only 2D DCT detector for E7 ablation."""

    def __init__(self, image_size: int = 224) -> None:
        super().__init__()
        self.freq_branch = FrequencyDCTBranch(image_size=image_size)
        self.head = nn.Linear(256, 1)

    def forward(self, gray: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_freq = self.freq_branch(gray)
        return {"main": self.head(f_freq)}


class DualBranchDCTDetector(nn.Module):
    """Position-Preserving 2D DCT Dual-Branch CNN (~4.9M parameters).

    * Spatial Branch: pretrained timm `efficientnet_b0` -> (B, 1280, 7, 7) [Grad-CAM hook]
      -> GAP -> (B, 1280) + aux head Linear(1280, 1).
    * Frequency Branch: un-normalized [0, 1] grayscale -> Ortho 2D DCT -> log(|X|+1e-6)
      -> per-sample z-score -> 4 strided conv blocks -> 1x1 conv + AdaptiveAvgPool2d((4, 4))
      -> Linear(1024, 256) + aux head Linear(256, 1).
    * Fusion Head: concat (B, 1536) -> LayerNorm(1536) -> Linear(1536, 256) + ReLU
      + Dropout(0.3) -> Linear(256, 1).
    """

    def __init__(
        self,
        pretrained: bool = True,
        image_size: int = 224,
        use_aux: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.use_aux = use_aux

        # Spatial RGB backbone (head removed; returns (B, 1280, 7, 7))
        self.spatial_backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.spatial_aux_head = nn.Linear(1280, 1)

        # Frequency 2D DCT branch -> (B, 256)
        self.freq_branch = FrequencyDCTBranch(image_size=image_size)
        self.freq_aux_head = nn.Linear(256, 1)

        # Fusion head: [f_spatial || f_freq] (1536) -> 256 -> 1
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(1280 + 256),
            nn.Linear(1280 + 256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return final spatial conv layer producing `(B, 1280, 7, 7)` for Grad-CAM."""
        return self.spatial_backbone.conv_head

    def forward(
        self, rgb: torch.Tensor, gray: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        spatial_map = self.spatial_backbone(rgb)  # (B, 1280, 7, 7)
        f_spatial = self.spatial_pool(spatial_map).flatten(1)  # (B, 1280)
        f_freq = self.freq_branch(gray)  # (B, 256)

        fused = torch.cat([f_spatial, f_freq], dim=1)  # (B, 1536)
        y_main = self.fusion_head(fused)

        out: Dict[str, torch.Tensor] = {"main": y_main}
        if self.use_aux:
            out["spatial"] = self.spatial_aux_head(f_spatial)
            out["freq"] = self.freq_aux_head(f_freq)
        return out
