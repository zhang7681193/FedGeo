"""Interoperability helpers for downstream FedGeo consumers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fedgeo.geometry import load_round_geometry_outputs


def load_fedadaptermanifold_inputs(geometry_outputs_dir: str | Path, round_id: int) -> dict[str, Any]:
    """Load geometry needed by FedAdapterManifold.

    FedAdapterManifold should treat the geometry graph as the client manifold
    adjacency and prototypes as class-conditional anchors.
    """
    data = load_round_geometry_outputs(geometry_outputs_dir, round_id)
    client_ids = _client_ids(data["client_signatures"])
    return {
        "round_id": round_id,
        "client_ids": client_ids,
        "client_signatures": data["client_signatures"],
        "d_geo": data["d_geo"],
        "geometry_graph": data["geometry_graph"],
        "prototypes": data["prototypes"],
        "novelty_scores": data["novelty_scores"],
    }


def load_fedrisk_inputs(geometry_outputs_dir: str | Path, round_id: int) -> dict[str, Any]:
    """Load geometry needed by FedRisk.

    FedRisk should use mean geometry distance, novelty, and coverage deficit as
    risk features before mixing in accuracy/drop/drift diagnostics.
    """
    data = load_round_geometry_outputs(geometry_outputs_dir, round_id)
    d_geo = np.asarray(data["d_geo"], dtype=float)
    client_ids = _client_ids(data["client_signatures"])
    mean_geo_distance = _mean_offdiag_distance(d_geo, client_ids)
    return {
        "round_id": round_id,
        "client_ids": client_ids,
        "client_signatures": data["client_signatures"],
        "d_geo": d_geo,
        "geometry_graph": data["geometry_graph"],
        "mean_geo_distance": mean_geo_distance,
        "novelty_scores": data["novelty_scores"],
        "coverage_deficit": data["coverage_deficit"],
        "risk_geo_scores": data["risk_geo_scores"],
        "label_breadth_scores": data["label_breadth_scores"],
        "feature_energy_deficit": data["feature_energy_deficit"],
        "prototypes": data["prototypes"],
    }


def load_fedrisk_model_outputs(artifacts_path: str | Path) -> dict[str, np.ndarray]:
    """Load one `fedrisk_artifacts/model_outputs_round_{t}.npz` file."""
    with np.load(artifacts_path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _client_ids(signatures: list[Any]) -> list[int]:
    client_ids: list[int] = []
    for signature in signatures:
        if isinstance(signature, dict):
            client_ids.append(int(signature["client_id"]))
        else:
            client_ids.append(int(signature.client_id))
    return client_ids


def _mean_offdiag_distance(matrix: np.ndarray, client_ids: list[int]) -> dict[int, float]:
    if matrix.shape[0] == 0:
        return {}
    if len(client_ids) != matrix.shape[0]:
        raise ValueError(
            f"Expected {matrix.shape[0]} client ids for d_geo rows, got {len(client_ids)}."
        )
    if matrix.shape[0] == 1:
        client_id = client_ids[0] if client_ids else 0
        return {client_id: 0.0}
    masked = matrix.copy()
    np.fill_diagonal(masked, np.nan)
    means = np.nanmean(masked, axis=1)
    return {client_id: float(means[idx]) for idx, client_id in enumerate(client_ids)}
