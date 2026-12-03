"""Section 5.1 Spatial CNN Baselines: EfficientNet-B0 and ResNet-50 (timm)."""

from __future__ import annotations

from typing import Dict

import timm
import torch
import torch.nn as nn


class SpatialCNNDetector(nn.Module):
    """Pretrained timm spatial CNN returning `{'main': logits}` of shape `(B, 1)`."""

    def __init__(self, backbone_name: str, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.net = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=1
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        if "efficientnet" in self.backbone_name:
            return self.net.conv_head
        if "resnet" in self.backbone_name:
            return self.net.layer4[-1]
        raise NotImplementedError(f"Grad-CAM layer not mapped for {self.backbone_name}")

    def forward(self, rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.net(rgb)
        return {"main": logits}


def build_efficientnet_b0(pretrained: bool = True) -> SpatialCNNDetector:
    return SpatialCNNDetector("efficientnet_b0", pretrained=pretrained)


def build_resnet50(pretrained: bool = True) -> SpatialCNNDetector:
    return SpatialCNNDetector("resnet50", pretrained=pretrained)
