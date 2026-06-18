"""Semantic smoke test for FedBN's client-local BatchNorm state."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.fl import FederatedClient, FederatedServer
from fedgeo.fl.server import _batchnorm_state_keys


class TinyBNNet(nn.Module):
    feature_dim = 4

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(4)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(4, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn(self.conv(x)), inplace=False)).flatten(1)
        return x

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


def _dataset(seed: int, shift: float) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(12, 3, 16, 16, generator=generator) + shift
    labels = torch.tensor([0, 1] * 6, dtype=torch.long)
    return TensorDataset(images, labels)


def _config() -> dict:
    return {
        "run": {"seed": 0, "device": "cpu"},
        "fedrisk_artifacts_dir": "fedrisk_artifacts",
        "fedrisk": {"enabled": True, "cal_fraction": 0.5, "split_mode": "prefix", "include_features": True},
        "data": {
            "dataset": "fedbn_smoke",
            "partition": "in_memory",
            "num_classes": 2,
            "batch_size": 6,
            "num_workers": 0,
            "pin_memory": False,
        },
        "model": {"name": "tiny_bn", "num_classes": 2},
        "training": {
            "rounds": 2,
            "local_epochs": 1,
            "optimizer": "sgd",
            "lr": 0.01,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "client_fraction": 1.0,
            "eval_every": 1,
        },
        "geometry": {
            "enabled": True,
            "max_batches": None,
            "distance_weights": {"proto": 1.0, "cov": 0.2, "radius": 0.2, "uncertainty": 0.2, "label": 0.5, "missing": 1.0},
            "graph_tau": 1.0,
            "novelty_k": 1,
        },
        "diagnostics": {"enabled": True},
        "communication": {"total_fraction": 1.0, "min_fraction": 1.0},
        "fedgeo": {},
    }


def main() -> None:
    config = _config()
    clients = [
        FederatedClient(0, _dataset(0, -1.0), _dataset(10, -1.0), config),
        FederatedClient(1, _dataset(1, 1.0), _dataset(11, 1.0), config),
    ]
    model = TinyBNNet(num_classes=2)
    bn_keys = _batchnorm_state_keys(model)
    initial_bn_state = {key: value.detach().clone() for key, value in model.state_dict().items() if key in bn_keys}

    with tempfile.TemporaryDirectory() as tmp:
        server = FederatedServer(model, clients, config, method="fedbn", run_dir=Path(tmp) / "fedbn")
        server.run()

        assert set(server.client_bn_states.keys()) == {0, 1}
        for state in server.client_bn_states.values():
            assert bn_keys.issubset(set(state.keys()))

        final_state = server.model.state_dict()
        for key, value in initial_bn_state.items():
            assert torch.equal(final_state[key].detach().cpu(), value.detach().cpu())

        mean0 = server.client_bn_states[0]["bn.running_mean"]
        mean1 = server.client_bn_states[1]["bn.running_mean"]
        assert not torch.allclose(mean0, mean1)
        assert (Path(tmp) / "fedbn" / "fedrisk_artifacts" / "model_outputs_round_1.npz").exists()

    print("FedBN semantic checks passed.")


if __name__ == "__main__":
    main()
