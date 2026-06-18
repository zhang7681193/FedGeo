"""CLIP visual backbone wrappers for feature-geometry audits."""

from __future__ import annotations

import torch
from torch import nn


class CLIPVisionClassifier(nn.Module):
    """Frozen CLIP image encoder with a trainable linear classifier.

    The domain loaders in this repository use ImageNet normalization. CLIP
    expects its own normalization, so this wrapper converts inputs back to
    image space and then applies CLIP statistics before encoding.
    """

    feature_dim = 512

    def __init__(
        self,
        num_classes: int,
        model_name: str = "ViT-B/16",
        freeze_backbone: bool = True,
        input_normalization: str = "imagenet",
    ) -> None:
        super().__init__()
        try:
            import clip
        except ImportError as exc:  # pragma: no cover - environment guidance
            raise RuntimeError("The `clip` package is required for CLIPVisionClassifier.") from exc

        clip_model, _ = clip.load(model_name, device="cpu", jit=False)
        self.clip_model = clip_model
        self.model_name = model_name
        self.input_normalization = input_normalization.lower()
        self.feature_dim = int(clip_model.visual.output_dim)
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        if freeze_backbone:
            for parameter in self.clip_model.parameters():
                parameter.requires_grad = False
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "clip_mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clip_std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip_model.eval()
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._normalize_for_clip(x)
        with torch.no_grad():
            features = self.clip_model.encode_image(x).float()
        return features

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits

    def _normalize_for_clip(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.input_normalization == "imagenet":
            x = x * self.imagenet_std + self.imagenet_mean
        elif self.input_normalization in {"none", "raw", "clip"}:
            pass
        else:
            raise ValueError(f"Unsupported CLIP input_normalization: {self.input_normalization}")
        if self.input_normalization != "clip":
            x = x.clamp(0.0, 1.0)
            x = (x - self.clip_mean) / self.clip_std
        return x
