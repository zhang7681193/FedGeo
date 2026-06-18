"""CIFAR-compatible ResNet18 wrapper."""

from __future__ import annotations

import torch
from torch import nn


class ResNet18CIFAR(nn.Module):
    """ResNet18 adapted for 32x32 images and feature extraction."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        try:
            from torchvision.models import resnet18
        except ImportError as exc:  # pragma: no cover - environment guidance
            raise RuntimeError("torchvision is required for ResNet18CIFAR.") from exc

        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.backbone.maxpool = nn.Identity()
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.feature_dim = feature_dim
        self.classifier = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


class ResNet18Vision(nn.Module):
    """ImageNet-style ResNet18 for domain visual recognition."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:  # pragma: no cover - environment guidance
            raise RuntimeError("torchvision is required for ResNet18Vision.") from exc

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.feature_dim = feature_dim
        self.classifier = nn.Linear(feature_dim, num_classes)
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits
