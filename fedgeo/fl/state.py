"""Round update containers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class ClientUpdate:
    client_id: int
    num_samples: int
    delta: dict[str, torch.Tensor]
    train_metrics: dict[str, float]
    state: dict[str, torch.Tensor] | None = None
    control_delta: dict[str, torch.Tensor] | None = None
    mask: torch.Tensor | None = None
    communication_fraction: float = 1.0
    communication_coordinates: int = 0
    extra: dict[str, float] = field(default_factory=dict)
