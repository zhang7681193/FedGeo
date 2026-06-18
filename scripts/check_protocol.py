"""Smoke-test the shared geometry output protocol."""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.geometry import (
    ClientVisualSignature,
    build_geometry_graph,
    compute_coverage_deficit_scores,
    compute_distance_matrix,
    compute_novelty_scores,
    compute_risk_geometry_scores,
    export_round_geometry_outputs,
    load_round_geometry_outputs,
)


def _signature(client_id: int, shift: float) -> ClientVisualSignature:
    return ClientVisualSignature(
        client_id=client_id,
        round_id=0,
        prototypes={0: torch.tensor([shift, 0.0]), 1: torch.tensor([0.0, shift])},
        variances={0: torch.tensor([0.1, 0.2]), 1: torch.tensor([0.2, 0.1])},
        radii={0: 0.5 + shift, 1: 0.7 + shift},
        uncertainties={0: 0.2 + shift, 1: 0.3 + shift},
        counts={0: 10, 1: 5},
        label_histogram=torch.tensor([10, 5]),
    )


def main() -> None:
    signatures = [_signature(0, 0.0), _signature(1, 1.0)]
    d_geo, _components, _client_ids = compute_distance_matrix(signatures)
    graph = build_geometry_graph(d_geo, tau=1.0)
    novelty = compute_novelty_scores(d_geo, k=1)
    coverage = compute_coverage_deficit_scores(signatures)
    risk_geo = compute_risk_geometry_scores(signatures, distance_matrix=d_geo)
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp) / "geometry_outputs"
        export_round_geometry_outputs(output_dir, 0, signatures, d_geo, graph, novelty, coverage, risk_geo_scores=risk_geo)
        loaded = load_round_geometry_outputs(output_dir, 0)
        assert loaded["d_geo"].shape == (2, 2)
        assert loaded["geometry_graph"].shape == (2, 2)
        assert set(loaded["prototypes"].keys()) == {0, 1}
        assert set(loaded["novelty_scores"].keys()) == {0, 1}
        assert set(loaded["coverage_deficit"].keys()) == {0, 1}
        assert set(loaded["risk_geo_scores"].keys()) == {0, 1}
        assert set(loaded["label_breadth_scores"].keys()) == {0, 1}
        assert set(loaded["feature_energy_deficit"].keys()) == {0, 1}
    print("FedGeo geometry protocol checks passed.")


if __name__ == "__main__":
    main()
