"""Smoke-test FedGeo Pareto gate logging and candidate selection."""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.fl import FederatedClient, FederatedServer
from fedgeo.models.simple_cnn import SimpleCNN


def _dataset(seed: int, label: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(12, 3, 32, 32, generator=generator) + float(label) * 0.25
    labels = torch.full((12,), int(label), dtype=torch.long)
    return TensorDataset(images, labels)


def _config() -> dict:
    return {
        "run": {"seed": 9, "device": "cpu"},
        "fedrisk_artifacts_dir": "fedrisk_artifacts",
        "fedrisk": {"enabled": False},
        "data": {
            "dataset": "pareto_gate_smoke",
            "partition": "in_memory",
            "num_classes": 2,
            "batch_size": 6,
            "num_workers": 0,
            "pin_memory": False,
        },
        "model": {"name": "simple_cnn", "num_classes": 2},
        "training": {
            "rounds": 1,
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
            "graph_tau": 1.0,
            "novelty_k": 1,
            "distance_weights": {"proto": 1.0, "cov": 0.2, "radius": 0.2, "uncertainty": 0.2, "label": 0.5, "missing": 1.0},
        },
        "diagnostics": {"enabled": True},
        "communication": {
            "sparse_methods": ["fedgeo_full"],
            "budget_basis": "active",
            "total_fraction": 0.5,
            "min_fraction": 0.1,
            "eta": 3.0,
            "mu": 0.1,
            "lambda_privacy": 0.0,
            "utility_mode": "abs_delta",
        },
        "fedgeo": {
            "agg_gamma": 0.0,
            "fair_gamma": 1.0,
            "fair_coverage_weight": 1.0,
            "performance_risk_weight": 1.0,
            "max_weight_ratio": 2.0,
            "max_client_weight": 0.8,
            "pareto_gate_enabled": True,
            "pareto_gate_steps": 3,
            "pareto_gate_mean_tolerance": 0.5,
            "pareto_gate_worst_acc_tolerance": 0.5,
            "pareto_gate_worst_risk_tolerance": 0.5,
        },
    }


def main() -> None:
    config = _config()
    clients = [
        FederatedClient(0, _dataset(1, 0), _dataset(11, 0), config),
        FederatedClient(1, _dataset(2, 1), _dataset(12, 1), config),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "pareto_gate"
        server = FederatedServer(SimpleCNN(num_classes=2), clients, config, method="fedgeo_full", run_dir=run_dir)
        server.run()
        gate_path = run_dir / "pareto_gate.csv"
        assert gate_path.exists()
        with gate_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 4
        selected = [row for row in rows if int(row["selected"]) == 1]
        assert len(selected) == 1
        assert 0.0 <= float(selected[0]["beta"]) <= 1.0
    print("FedGeo Pareto gate semantics checks passed.")


if __name__ == "__main__":
    main()
