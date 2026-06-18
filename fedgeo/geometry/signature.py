"""Client visual signature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class ClientVisualSignature:
    """Class-conditional visual geometry for one client and one round."""

    client_id: int
    round_id: int
    prototypes: dict[int, torch.Tensor]
    variances: dict[int, torch.Tensor]
    radii: dict[int, float]
    uncertainties: dict[int, float]
    counts: dict[int, int]
    label_histogram: torch.Tensor

    @property
    def num_classes(self) -> int:
        return int(self.label_histogram.numel())

    @property
    def feature_dim(self) -> int:
        for prototype in self.prototypes.values():
            if prototype.ndim == 1:
                return int(prototype.numel())
        return 0

    def present_mask(self) -> np.ndarray:
        return np.asarray([self.counts.get(cls, 0) > 0 for cls in range(self.num_classes)], dtype=bool)

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Convert the protocol object to dense arrays for distance math."""
        feature_dim = self.feature_dim
        prototypes = np.zeros((self.num_classes, feature_dim), dtype=np.float32)
        variances = np.zeros((self.num_classes, feature_dim), dtype=np.float32)
        radii = np.zeros(self.num_classes, dtype=np.float32)
        uncertainties = np.zeros(self.num_classes, dtype=np.float32)
        counts = np.zeros(self.num_classes, dtype=np.int64)
        for cls in range(self.num_classes):
            if cls in self.prototypes:
                prototypes[cls] = self.prototypes[cls].detach().cpu().float().numpy()
            if cls in self.variances:
                variances[cls] = self.variances[cls].detach().cpu().float().numpy()
            radii[cls] = float(self.radii.get(cls, 0.0))
            uncertainties[cls] = float(self.uncertainties.get(cls, 0.0))
            counts[cls] = int(self.counts.get(cls, 0))
        return {
            "prototypes": prototypes,
            "variances": variances,
            "radii": radii,
            "uncertainties": uncertainties,
            "counts": counts,
            "label_histogram": self.label_histogram.detach().cpu().numpy().astype(np.int64),
        }

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        arrays = self.as_arrays()
        for cls in range(self.num_classes):
            rows.append(
                {
                    "round": self.round_id,
                    "client_id": self.client_id,
                    "class_id": cls,
                    "count": int(arrays["counts"][cls]),
                    "label_histogram": int(arrays["label_histogram"][cls]),
                    "radius": float(arrays["radii"][cls]),
                    "uncertainty": float(arrays["uncertainties"][cls]),
                    "prototype": arrays["prototypes"][cls].tolist(),
                    "variance": arrays["variances"][cls].tolist(),
                    "prototype_norm": float(np.linalg.norm(arrays["prototypes"][cls])),
                    "variance_mean": float(np.mean(arrays["variances"][cls])),
                }
            )
        return rows


def _extract_features(model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "extract_features"):
        return model.extract_features(inputs)
    outputs = model(inputs, return_features=True)
    if isinstance(outputs, tuple) and len(outputs) == 2:
        return outputs[1]
    raise AttributeError("Model must expose extract_features or return_features=True.")


@torch.no_grad()
def compute_client_visual_signature(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    client_id: int,
    round_id: int,
    num_classes: int,
    device: torch.device | str,
    max_batches: int | None = None,
) -> ClientVisualSignature:
    """Compute class-conditional features, variances, radii, and uncertainty."""
    model_was_training = model.training
    model.eval()
    device = torch.device(device)
    model.to(device)

    feature_buckets: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
    counts = torch.zeros(num_classes, dtype=torch.long)

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        inputs = inputs.to(device)
        targets = targets.to(device).view(-1).long()
        features = _extract_features(model, inputs).detach().float().cpu()
        targets_cpu = targets.detach().cpu()
        for cls in range(num_classes):
            mask = targets_cpu == cls
            if not bool(mask.any()):
                continue
            cls_features = features[mask]
            feature_buckets[cls].append(cls_features)
            counts[cls] += int(mask.sum().item())

    feature_dim = next((int(bucket[0].shape[1]) for bucket in feature_buckets if bucket), 0)
    prototypes = torch.zeros((num_classes, feature_dim), dtype=torch.float32)
    variances = torch.zeros((num_classes, feature_dim), dtype=torch.float32)
    radii = torch.zeros(num_classes, dtype=torch.float32)
    uncertainties = torch.zeros(num_classes, dtype=torch.float32)
    for cls in range(num_classes):
        if counts[cls] > 0 and feature_buckets[cls]:
            cls_features = torch.cat(feature_buckets[cls], dim=0)
            prototypes[cls] = cls_features.mean(dim=0)
            variances[cls] = torch.var(cls_features, dim=0, unbiased=False)
            distances = torch.linalg.norm(cls_features - prototypes[cls], dim=1)
            radii[cls] = distances.mean()
            uncertainties[cls] = distances.std(unbiased=False) + torch.mean(variances[cls])

    if model_was_training:
        model.train()

    prototype_dict: dict[int, torch.Tensor] = {}
    variance_dict: dict[int, torch.Tensor] = {}
    radius_dict: dict[int, float] = {}
    uncertainty_dict: dict[int, float] = {}
    count_dict: dict[int, int] = {}
    for cls in range(num_classes):
        prototype_dict[cls] = prototypes[cls].detach().cpu()
        variance_dict[cls] = variances[cls].detach().cpu()
        radius_dict[cls] = float(radii[cls].item())
        uncertainty_dict[cls] = float(uncertainties[cls].item())
        count_dict[cls] = int(counts[cls].item())

    return ClientVisualSignature(
        client_id=client_id,
        round_id=round_id,
        prototypes=prototype_dict,
        variances=variance_dict,
        radii=radius_dict,
        uncertainties=uncertainty_dict,
        counts=count_dict,
        label_histogram=counts.detach().cpu(),
    )
