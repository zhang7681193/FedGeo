"""Run a tiny in-memory FedAvg round to validate the server path."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.fl import FederatedClient, FederatedServer
from fedgeo.models.simple_cnn import SimpleCNN


def _dataset(seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(12, 3, 32, 32, generator=generator)
    labels = torch.tensor([0, 1] * 6, dtype=torch.long)
    return TensorDataset(images, labels)


def main() -> None:
    config = {
        "run": {"seed": 0, "device": "cpu"},
        "fedrisk_artifacts_dir": "fedrisk_artifacts",
        "fedrisk": {"enabled": True, "cal_fraction": 0.5, "split_mode": "prefix", "include_features": True},
        "data": {
            "dataset": "smoke",
            "partition": "in_memory",
            "num_classes": 2,
            "batch_size": 4,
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
            "fedprox_mu": 0.0,
            "client_fraction": 1.0,
            "eval_every": 1,
        },
        "geometry": {
            "enabled": True,
            "max_batches": None,
            "distance_weights": {
                "proto": 1.0,
                "cov": 0.2,
                "radius": 0.2,
                "uncertainty": 0.2,
                "label": 0.5,
                "missing": 1.0,
            },
            "graph_tau": 1.0,
            "novelty_k": 1,
        },
        "communication": {
            "total_fraction": 0.1,
            "min_fraction": 0.02,
            "eta": 3.0,
            "mu": 0.1,
            "lambda_privacy": 0.0,
            "layer_privacy_risk": {"default": 0.0},
        },
        "fedgeo": {
            "agg_gamma": 1.0,
            "fair_gamma": 0.5,
            "fair_novelty_weight": 0.0,
            "max_weight_ratio": 1.75,
            "max_client_weight": 0.45,
        },
    }
    clients = [
        FederatedClient(0, _dataset(0), _dataset(10), config),
        FederatedClient(1, _dataset(1), _dataset(11), config),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        server = FederatedServer(SimpleCNN(num_classes=2), clients, config, method="fedavg", run_dir=run_dir)
        server.run()
        required = [
            run_dir / "metrics.csv",
            run_dir / "per_client_metrics.csv",
            run_dir / "hypothesis_summary.csv",
            run_dir / "hypothesis_report.md",
            run_dir / "geometry_outputs" / "client_signatures_round_0.pkl",
            run_dir / "geometry_outputs" / "d_geo_round_0.npy",
            run_dir / "geometry_outputs" / "geometry_graph_round_0.npy",
            run_dir / "geometry_outputs" / "novelty_scores_round_0.csv",
            run_dir / "geometry_outputs" / "coverage_deficit_round_0.csv",
            run_dir / "geometry_outputs" / "prototypes_round_0.pkl",
            run_dir / "geometry_outputs" / "feature_energy_deficit_round_0.csv",
            run_dir / "fedrisk_artifacts" / "model_outputs_round_0.npz",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise SystemExit(f"Missing smoke outputs: {missing}")
        with np.load(run_dir / "fedrisk_artifacts" / "model_outputs_round_0.npz") as artifact:
            for key in [
                "cal_logits",
                "cal_labels",
                "cal_client_ids",
                "test_logits",
                "test_labels",
                "test_client_ids",
                "cal_features",
                "test_features",
            ]:
                assert key in artifact.files
            assert artifact["cal_logits"].shape == (12, 2)
            assert artifact["test_logits"].shape == (12, 2)
            assert artifact["cal_features"].shape[0] == 12
            assert artifact["test_features"].shape[0] == 12
    print("FedGeo FedAvg smoke checks passed.")


if __name__ == "__main__":
    main()
