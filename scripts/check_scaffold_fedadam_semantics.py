from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.fl import FederatedClient, FederatedServer
from fedgeo.fl.state import ClientUpdate


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3 * 4 * 4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(inputs))


def _config() -> dict:
    return {
        "run": {"seed": 0, "device": "cpu"},
        "data": {
            "dataset": "toy",
            "partition": "in_memory",
            "num_classes": 2,
            "batch_size": 8,
            "num_workers": 0,
            "pin_memory": False,
        },
        "training": {
            "rounds": 1,
            "local_epochs": 1,
            "optimizer": "sgd",
            "lr": 0.01,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "client_fraction": 1.0,
        },
        "geometry": {"enabled": False},
        "diagnostics": {"enabled": False},
        "method_defaults": {
            "scaffold_lr": 0.01,
            "scaffold_momentum": 0.0,
            "fedopt_server_lr": 1.0,
            "fedopt_momentum": 0.0,
            "fedadam_server_lr": 0.01,
            "fedadam_beta1": 0.9,
            "fedadam_beta2": 0.99,
            "fedadam_tau": 1.0e-2,
        },
    }


def _dataset(seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(8, 3, 4, 4, generator=generator)
    labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    return TensorDataset(inputs, labels)


def _client(client_id: int, config: dict) -> FederatedClient:
    return FederatedClient(client_id, _dataset(client_id), _dataset(100 + client_id), config)


def _zero_controls(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: torch.zeros_like(param.detach().float().cpu()) for name, param in model.named_parameters()}


def _assert_state_close(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor], atol: float = 1e-7) -> None:
    assert left.keys() == right.keys()
    for key in left.keys():
        assert torch.allclose(left[key], right[key], atol=atol, rtol=0.0), key


def check_scaffold_zero_control_matches_fedavg() -> None:
    config = _config()
    client = _client(0, config)
    model = TinyNet()
    controls = _zero_controls(model)

    torch.manual_seed(123)
    fedavg_update = client.train(copy.deepcopy(model), "cpu")
    torch.manual_seed(123)
    scaffold_update = client.train(
        copy.deepcopy(model),
        "cpu",
        scaffold_global_control=controls,
        scaffold_client_control=controls,
        local_lr=0.01,
        local_momentum=0.0,
    )

    _assert_state_close(dict(fedavg_update.delta), dict(scaffold_update.delta))
    assert scaffold_update.control_delta
    assert float(scaffold_update.train_metrics["local_momentum"]) == 0.0
    for value in scaffold_update.control_delta.values():
        assert torch.isfinite(value).all()


def check_scaffold_global_control_uses_uniform_selected_mean() -> None:
    config = _config()
    clients = [_client(0, config), _client(1, config)]
    with tempfile.TemporaryDirectory() as tmp:
        server = FederatedServer(TinyNet(), clients, config, method="scaffold", run_dir=Path(tmp) / "scaffold")
        control_delta_a = {}
        control_delta_b = {}
        deltas = {}
        for name, param in server.model.named_parameters():
            template = torch.zeros_like(param.detach().float().cpu())
            deltas[name] = template
            control_delta_a[name] = torch.ones_like(template)
            control_delta_b[name] = torch.ones_like(template) * 3.0
        updates = [
            ClientUpdate(0, 90, copy.deepcopy(deltas), {}, control_delta=control_delta_a),
            ClientUpdate(1, 10, copy.deepcopy(deltas), {}, control_delta=control_delta_b),
        ]
        server._update_scaffold_controls(updates, np.asarray([0.9, 0.1], dtype=float))
        for name in server.parameter_state_keys:
            expected = torch.ones_like(server.scaffold_global_control[name]) * 2.0
            assert torch.allclose(server.scaffold_global_control[name], expected), name


def check_fedopt_and_fedadam_update_direction_and_scale() -> None:
    config = _config()
    clients = [_client(0, config), _client(1, config)]
    aggregate = {name: torch.ones_like(param.detach().float().cpu()) * 0.1 for name, param in TinyNet().named_parameters()}

    with tempfile.TemporaryDirectory() as tmp:
        fedopt = FederatedServer(TinyNet(), clients, config, method="fedopt", run_dir=Path(tmp) / "fedopt")
        fedopt_delta = fedopt._server_optimizer_delta(aggregate)
        _assert_state_close(dict(fedopt_delta), aggregate)

        fedadam = FederatedServer(TinyNet(), clients, config, method="fedadam", run_dir=Path(tmp) / "fedadam")
        adam_delta = fedadam._server_optimizer_delta(aggregate)
        lr = float(config["method_defaults"]["fedadam_server_lr"])
        for key, value in adam_delta.items():
            assert torch.all(value > 0), key
            assert float(torch.max(torch.abs(value)).item()) <= lr + 1e-7, key


def main() -> None:
    check_scaffold_zero_control_matches_fedavg()
    check_scaffold_global_control_uses_uniform_selected_mean()
    check_fedopt_and_fedadam_update_direction_and_scale()
    print("SCAFFOLD/FedAdam semantic checks passed.")


if __name__ == "__main__":
    main()
