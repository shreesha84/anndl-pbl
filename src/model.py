"""Neural network model definitions for fake vs. real image detection."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("efficientnet_b0", "resnet50", "convnext_tiny")


class FakeImageDetector(nn.Module):
    """Binary image classifier built on a pretrained CNN backbone.

    Outputs a single raw logit per image (shape ``[B]``) suitable for
    ``nn.BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Choose from {SUPPORTED_BACKBONES}."
            )

        self.backbone_name = backbone

        if backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout, inplace=True),
                nn.Linear(in_features, 1),
            )
            self.net = net
            self._head = self.net.classifier

        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, 1),
            )
            self.net = net
            self._head = self.net.fc

        elif backbone == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = models.convnext_tiny(weights=weights)
            in_features = net.classifier[2].in_features
            net.classifier[2] = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, 1),
            )
            self.net = net
            self._head = self.net.classifier

    def freeze_backbone(self) -> None:
        """Freeze all backbone weights while keeping the classification head trainable."""
        for param in self.net.parameters():
            param.requires_grad = False
        for param in self._head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all model weights for full end-to-end fine-tuning."""
        for param in self.net.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_model(
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    dropout: float = 0.3,
) -> FakeImageDetector:
    """Factory function to construct a ``FakeImageDetector``."""
    return FakeImageDetector(backbone=backbone, pretrained=pretrained, dropout=dropout)
