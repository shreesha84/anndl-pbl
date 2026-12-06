"""Section 7.5 Publishable Novelty (E9):
Spectrum-Gated Frozen CLIP ViT-L/14 + YCbCr Position-Preserving 2D DCT Hybrid.

Supports all 3 mandatory E9 component ablations:
  * `e9_a`: Frozen CLIP + Grayscale 1-ch DCT (static concat, no gate, no chroma)
  * `e9_b`: Frozen CLIP + YCbCr 3-ch DCT + Spectrum-Aware Per-Sample Gate alpha(x)
  * `e9_full`: Same as `e9_b`, trained with Forensic Debiasing (ToGray p=0.10 + distortion aug)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.models.dual_branch import _make_ortho_dct_matrix


def rgb01_to_ycbcr01(rgb01: torch.Tensor) -> torch.Tensor:
    """Convert un-normalized RGB in [0, 1] `(B, 3, H, W)` to ITU-R BT.601 YCbCr in [0, 1]."""
    r = rgb01[:, 0:1, :, :]
    g = rgb01[:, 1:2, :, :]
    b = rgb01[:, 2:3, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1).clamp(0.0, 1.0)


def rgb01_to_gray01(rgb01: torch.Tensor) -> torch.Tensor:
    """Convert un-normalized RGB in [0, 1] `(B, 3, H, W)` to 1-ch luminance in [0, 1]."""
    return (0.299 * rgb01[:, 0:1] + 0.587 * rgb01[:, 1:2] + 0.114 * rgb01[:, 2:3]).clamp(0.0, 1.0)


class MultiChannelOrthoDCT2D(nn.Module):
    """Exact per-channel orthonormal 2D DCT-II -> log(|X| + eps) -> per-sample z-score
    + radial band-energy descriptor s(x) for spectrum-aware gating.
    """

    def __init__(self, size: int = 224, eps: float = 1e-6) -> None:
        super().__init__()
        self.size = size
        self.eps = eps
        self.register_buffer("dct_mat", _make_ortho_dct_matrix(size), persistent=False)

        # Precompute radial frequency band masks on the (size, size) 2D DCT plane
        yy, xx = torch.meshgrid(
            torch.arange(size, dtype=torch.float32),
            torch.arange(size, dtype=torch.float32),
            indexing="ij",
        )
        r = torch.sqrt(xx * xx + yy * yy)
        r_norm = r / (r.max().clamp(min=1.0))

        low_mask = (r_norm < 0.20).to(torch.float32)
        mid_mask = ((r_norm >= 0.20) & (r_norm < 0.55)).to(torch.float32)
        high_mask = (r_norm >= 0.55).to(torch.float32)

        self.register_buffer("low_mask", low_mask / low_mask.sum().clamp(min=1.0), persistent=False)
        self.register_buffer("mid_mask", mid_mask / mid_mask.sum().clamp(min=1.0), persistent=False)
        self.register_buffer("high_mask", high_mask / high_mask.sum().clamp(min=1.0), persistent=False)

    def forward(self, x01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(normed_log_dct, spectrum_stats)` where:
        * `normed_log_dct`: `(B, C, H, W)` per-sample per-channel z-scored log-DCT
        * `spectrum_stats`: `(B, 4*C)` [low_mean, mid_mean, high_mean, high_minus_low] per channel
        """
        in_dtype = x01.dtype
        x = x01.to(torch.float32)
        c = self.dct_mat.to(dtype=torch.float32, device=x.device)

        # Y = C @ X @ C^T along last 2 dims for every channel independently
        y = torch.matmul(torch.matmul(c, x), c.t())
        log_mag = torch.log(torch.abs(y) + self.eps)

        # Radial band-energy statistics (before z-scoring, so true high-freq attenuation is visible!)
        low_e = (log_mag * self.low_mask).sum(dim=(-2, -1))
        mid_e = (log_mag * self.mid_mask).sum(dim=(-2, -1))
        high_e = (log_mag * self.high_mask).sum(dim=(-2, -1))
        hl_diff = high_e - low_e
        # Stack to (B, 4*C)
        stats = torch.cat([low_e, mid_e, high_e, hl_diff], dim=1)

        # Per-sample, per-channel z-score normalization for conv encoder
        mean = log_mag.mean(dim=(-2, -1), keepdim=True)
        std = log_mag.std(dim=(-2, -1), keepdim=True, unbiased=False)
        normed = (log_mag - mean) / (std + self.eps)
        return normed.to(in_dtype), stats.to(in_dtype)


class YCbCrDCTEncoder(nn.Module):
    """Position-Preserving 2D DCT Conv Encoder supporting 1-ch (Gray) or 3-ch (YCbCr)."""

    def __init__(self, in_channels: int = 3, image_size: int = 224) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.dct = MultiChannelOrthoDCT2D(size=image_size, eps=1e-6)

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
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
        self.pos_pool = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec, stats = self.dct(x01)
        feat = self.pos_pool(self.encoder(spec))  # (B, 256)
        return feat, stats


class SpectrumGatedCLIPDCTHybrid(nn.Module):
    """E9 Novel Architecture: Spectrum-Gated Frozen CLIP + YCbCr 2D DCT (~1.1-1.2M trainable params).

    Inputs:
      * `clip_emb`: `(B, 768)` L2-normalized embedding from frozen CLIP ViT-L/14
      * `rgb01`: `(B, 3, 224, 224)` un-normalized RGB strictly in [0, 1]

    Outputs dict:
      * `main`: `(B, 1)` fused logit
      * `clip`: `(B, 1)` auxiliary semantic logit
      * `freq`: `(B, 1)` auxiliary frequency logit
      * `alpha`: `(B, 1)` learned per-image frequency reliability gate in (0, 1)
                 (for `e9_a` static concat, returns constant 0.5)
    """

    def __init__(
        self,
        variant: str = "e9_full",
        clip_dim: int = 768,
        embed_dim: int = 256,
        image_size: int = 224,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if variant not in ("e9_a", "e9_b", "e9_full"):
            raise ValueError(f"Unknown E9 variant: {variant}")
        self.variant = variant
        self.use_ycbcr = variant in ("e9_b", "e9_full")
        self.use_gate = variant in ("e9_b", "e9_full")

        # 1. Semantic projection from frozen 768-dim L2-norm CLIP embedding
        self.clip_proj = nn.Sequential(
            nn.Linear(clip_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.clip_aux_head = nn.Linear(embed_dim, 1)

        # 2. Frequency 2D DCT encoder (1-ch Grayscale for e9_a, 3-ch YCbCr for e9_b/e9_full)
        in_ch = 3 if self.use_ycbcr else 1
        self.freq_encoder = YCbCrDCTEncoder(in_channels=in_ch, image_size=image_size)
        self.freq_norm = nn.LayerNorm(embed_dim)
        self.freq_aux_head = nn.Linear(embed_dim, 1)

        # 3. Spectrum-aware per-sample reliability gate alpha(x) in (0, 1)
        if self.use_gate:
            stats_dim = 4 * in_ch  # 12 for YCbCr
            self.gate_net = nn.Sequential(
                nn.LayerNorm(stats_dim),
                nn.Linear(stats_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )
            self.fusion_head = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
            )
        else:
            self.gate_net = None
            self.fusion_head = nn.Sequential(
                nn.LayerNorm(embed_dim * 2),
                nn.Linear(embed_dim * 2, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
            )

    def forward(
        self, clip_emb: torch.Tensor, rgb01: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        f_clip = self.clip_proj(clip_emb)  # (B, 256)
        dct_in = rgb01_to_ycbcr01(rgb01) if self.use_ycbcr else rgb01_to_gray01(rgb01)
        f_freq_raw, spec_stats = self.freq_encoder(dct_in)
        f_freq = self.freq_norm(f_freq_raw)  # (B, 256)

        if self.use_gate and self.gate_net is not None:
            alpha = self.gate_net(spec_stats)  # (B, 1) in (0, 1)
            fused = (1.0 - alpha) * f_clip + alpha * f_freq
        else:
            alpha = torch.full((clip_emb.size(0), 1), 0.5, device=clip_emb.device, dtype=f_clip.dtype)
            fused = torch.cat([f_clip, f_freq], dim=1)

        return {
            "main": self.fusion_head(fused),
            "clip": self.clip_aux_head(f_clip),
            "freq": self.freq_aux_head(f_freq),
            "alpha": alpha,
        }
