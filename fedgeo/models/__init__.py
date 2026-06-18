"""Model factory."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fedgeo.config import get_cfg
from fedgeo.models.clip_vision import CLIPVisionClassifier
from fedgeo.models.resnet import ResNet18CIFAR, ResNet18Vision
from fedgeo.models.simple_cnn import SimpleCNN


def build_model(config: Mapping[str, Any]):
    name = str(get_cfg(config, "model.name", "simple_cnn")).lower()
    num_classes = int(get_cfg(config, "model.num_classes", get_cfg(config, "data.num_classes", 10)))
    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    if name in {"resnet18", "resnet18_cifar"}:
        return ResNet18CIFAR(num_classes=num_classes)
    if name in {"resnet18_vision", "resnet18_imagenet"}:
        return ResNet18Vision(
            num_classes=num_classes,
            pretrained=bool(get_cfg(config, "model.pretrained", False)),
            freeze_backbone=bool(get_cfg(config, "model.freeze_backbone", False)),
        )
    if name in {"clip_vit_b16", "clip-vit-b16", "clip"}:
        return CLIPVisionClassifier(
            num_classes=num_classes,
            model_name=str(get_cfg(config, "model.clip_model", "ViT-B/16")),
            freeze_backbone=bool(get_cfg(config, "model.freeze_backbone", True)),
            input_normalization=str(get_cfg(config, "model.input_normalization", "imagenet")),
        )
    raise ValueError(f"Unknown model name: {name}")


__all__ = ["build_model", "SimpleCNN", "ResNet18CIFAR", "ResNet18Vision", "CLIPVisionClassifier"]
