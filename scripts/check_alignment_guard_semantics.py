from __future__ import annotations

import numpy as np
import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.fl.aggregation import fedgeo_weights
from fedgeo.fl.state import ClientUpdate
from fedgeo.utils.params import flatten_state_dict


def _update(client_id: int, vector: list[float]) -> ClientUpdate:
    return ClientUpdate(
        client_id=client_id,
        num_samples=1,
        delta={"w": torch.tensor(vector, dtype=torch.float32)},
        train_metrics={"train_loss": 1.0, "train_acc": 0.0},
    )


def _aggregate(updates: list[ClientUpdate], weights: np.ndarray) -> torch.Tensor:
    flat = [flatten_state_dict(update.delta)[0].float() for update in updates]
    stacked = torch.stack(flat, dim=0)
    return torch.sum(stacked * torch.as_tensor(weights, dtype=torch.float32).view(-1, 1), dim=0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.clamp(torch.linalg.norm(a) * torch.linalg.norm(b), min=1e-12)
    return float((torch.dot(a, b) / denom).item())


def main() -> None:
    updates = [
        _update(0, [1.0, 0.0]),
        _update(1, [1.0, 0.0]),
        _update(2, [-1.0, 1.0]),
    ]
    base = np.asarray([1.0 / 3.0] * 3, dtype=float)
    base_aggregate = _aggregate(updates, base)
    guarded = fedgeo_weights(
        updates=updates,
        method="fedgeo_full",
        novelty=np.zeros(3),
        coverage_deficit=np.zeros(3),
        graph=np.ones((3, 3), dtype=float) / 3.0,
        risk_control_signal=np.asarray([0.0, 0.0, 1.0]),
        agg_gamma=0.0,
        fair_gamma=0.0,
        guarded_dro_rho=4.0,
        max_weight_ratio=10.0,
        alignment_guard_enabled=True,
        alignment_guard_epsilon=0.05,
        alignment_guard_quantile=0.75,
        alignment_guard_steps=20,
        alignment_guard_mean_min_cosine=0.25,
        alignment_guard_tail_min_cosine=0.0,
        alignment_guard_mean_progress_ratio=0.25,
    )
    aggregate = _aggregate(updates, guarded)
    assert abs(float(np.sum(guarded)) - 1.0) < 1e-6
    assert _cosine(aggregate, base_aggregate) >= 0.25 - 1e-6
    assert float(torch.dot(aggregate, base_aggregate).item()) >= 0.25 * float((torch.linalg.norm(base_aggregate) ** 2).item()) - 1e-6
    assert _cosine(aggregate, flatten_state_dict(updates[2].delta)[0].float()) >= -1e-6

    unguarded = fedgeo_weights(
        updates=updates,
        method="fedgeo_full",
        novelty=np.zeros(3),
        coverage_deficit=np.zeros(3),
        graph=np.ones((3, 3), dtype=float) / 3.0,
        risk_control_signal=np.asarray([0.0, 0.0, 1.0]),
        agg_gamma=0.0,
        fair_gamma=0.0,
        guarded_dro_rho=4.0,
        max_weight_ratio=10.0,
        alignment_guard_enabled=False,
    )
    unguarded_aggregate = _aggregate(updates, unguarded)
    assert _cosine(unguarded_aggregate, base_aggregate) < _cosine(aggregate, base_aggregate)
    print("FedGeo alignment guard semantics checks passed.")


if __name__ == "__main__":
    main()
