"""Tiny in-memory smoke tests for baseline and FedGeo method semantics."""

from __future__ import annotations

import csv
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


METHODS = [
    "fedavg",
    "fedprox",
    "fedbn",
    "fedproto",
    "scaffold",
    "fedopt",
    "fedadam",
    "qffl",
    "afl",
    "random_k",
    "topk",
    "utility_only",
    "fedgeo_diag",
    "fedgeo_agg",
    "fedgeo_comm",
    "fedgeo_fair",
    "fedgeo_full",
    "fedgeo_full_fedbn",
]


def _dataset(seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(10, 3, 32, 32, generator=generator)
    labels = torch.tensor([0, 1] * 5, dtype=torch.long)
    return TensorDataset(images, labels)


def _config() -> dict:
    return {
        "run": {"seed": 3, "device": "cpu"},
        "fedrisk_artifacts_dir": "fedrisk_artifacts",
        "fedrisk": {"enabled": True, "cal_fraction": 0.5, "split_mode": "prefix", "include_features": True},
        "data": {
            "dataset": "smoke",
            "partition": "in_memory",
            "num_classes": 2,
            "batch_size": 5,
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
        "diagnostics": {"enabled": True},
        "communication": {
            "total_fraction": 0.1,
            "min_fraction": 0.02,
            "eta": 3.0,
            "mu": 0.1,
            "lambda_privacy": 0.0,
            "utility_mode": "abs_delta",
            "layer_privacy_risk": {"classifier": 1.0, "default": 0.0},
        },
        "fedgeo": {
            "agg_gamma": 1.0,
            "fair_gamma": 0.5,
            "fair_novelty_weight": 0.0,
            "max_weight_ratio": 1.75,
            "max_client_weight": 0.45,
        },
        "method_defaults": {
            "fedprox_mu": 0.01,
            "qffl_q": 1.0,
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


def _clients(config: dict) -> list[FederatedClient]:
    return [
        FederatedClient(0, _dataset(0), _dataset(10), config),
        FederatedClient(1, _dataset(1), _dataset(11), config),
    ]


def _read_comm(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    for method in METHODS:
        config = _config()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / method
            server = FederatedServer(SimpleCNN(num_classes=2), _clients(config), config, method=method, run_dir=run_dir)
            server.run()
            assert (run_dir / "metrics.csv").exists()
            assert (run_dir / "diagnostics.csv").exists()
            assert (run_dir / "hypothesis_summary.csv").exists()
            assert (run_dir / "hypothesis_report.md").exists()
            assert (run_dir / "geometry_outputs" / "d_geo_round_0.npy").exists()
            assert (run_dir / "geometry_outputs" / "risk_geo_scores_round_0.csv").exists()
            assert (run_dir / "geometry_outputs" / "label_breadth_scores_round_0.csv").exists()
            assert (run_dir / "geometry_outputs" / "feature_energy_deficit_round_0.csv").exists()
            artifact_path = run_dir / "fedrisk_artifacts" / "model_outputs_round_0.npz"
            assert artifact_path.exists()
            with np.load(artifact_path) as artifact:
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
                assert artifact["cal_logits"].shape == (10, 2)
                assert artifact["test_logits"].shape == (10, 2)
                assert artifact["cal_features"].shape[0] == 10
                assert artifact["test_features"].shape[0] == 10
                assert set(artifact["cal_client_ids"].tolist()) == {0, 1}
                assert set(artifact["test_client_ids"].tolist()) == {0, 1}
            communication = _read_comm(run_dir / "communication.csv")
            fractions = [float(row["budget_fraction"]) for row in communication]
            if method in {"random_k", "topk", "utility_only", "fedgeo_comm", "fedgeo_full", "fedgeo_full_fedbn"}:
                assert all(0.0 < fraction < 1.0 for fraction in fractions)
            if method in {
                "fedavg",
                "fedprox",
                "fedbn",
                "fedproto",
                "scaffold",
                "fedopt",
                "fedadam",
                "qffl",
                "afl",
                "fedgeo_diag",
                "fedgeo_agg",
                "fedgeo_fair",
            }:
                assert all(fraction == 1.0 for fraction in fractions)
            if method == "fedprox":
                weight_rows = _read_comm(run_dir / "aggregation_weights.csv")
                assert all(float(row["fedprox_mu"]) > 0.0 for row in weight_rows)
            if method in {"qffl", "afl"}:
                weight_rows = _read_comm(run_dir / "aggregation_weights.csv")
                weights = [float(row["aggregation_weight"]) for row in weight_rows]
                assert abs(sum(weights) - 1.0) < 1e-5
    print("FedGeo method smoke checks passed.")


if __name__ == "__main__":
    main()
