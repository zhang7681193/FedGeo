"""Geometry export helpers."""

from __future__ import annotations

import pickle
import csv
from pathlib import Path
from typing import Any

import numpy as np

from fedgeo.geometry.novelty import (
    compute_feature_energy_deficit_scores,
    compute_label_breadth_scores,
    compute_risk_geometry_scores,
)
from fedgeo.geometry.signature import ClientVisualSignature
from fedgeo.utils.logging import CSVLogger


def export_signatures_csv(path: str | Path, signatures: list[ClientVisualSignature]) -> None:
    export_signatures_csv_with_metadata(path, signatures, metadata=None)


def export_signatures_csv_with_metadata(
    path: str | Path,
    signatures: list[ClientVisualSignature],
    metadata: dict[str, Any] | None = None,
) -> None:
    metadata = metadata or {}
    metadata_fields = list(metadata.keys())
    logger = CSVLogger(
        path,
        fieldnames=metadata_fields
        + [
            "round",
            "client_id",
            "class_id",
            "count",
            "label_histogram",
            "radius",
            "uncertainty",
            "prototype",
            "variance",
            "prototype_norm",
            "variance_mean",
        ],
    )
    for signature in signatures:
        for row in signature.to_rows():
            row = {**metadata, **row}
            logger.log(row)


def export_geometry_graph(path: str | Path, graph: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, graph)


def export_round_geometry_outputs(
    output_dir: str | Path,
    round_id: int,
    signatures: list[ClientVisualSignature],
    distance_matrix: np.ndarray,
    geometry_graph: np.ndarray,
    novelty_scores: np.ndarray,
    coverage_deficit_scores: np.ndarray,
    risk_geo_scores: np.ndarray | None = None,
    label_breadth_scores: np.ndarray | None = None,
    feature_energy_deficit_scores: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Export the stable geometry interface consumed by downstream projects."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = metadata or {}
    metadata_fields = list(metadata.keys())

    with (output_dir / f"client_signatures_round_{round_id}.pkl").open("wb") as handle:
        pickle.dump(signatures, handle)

    np.save(output_dir / f"d_geo_round_{round_id}.npy", distance_matrix)
    np.save(output_dir / f"geometry_graph_round_{round_id}.npy", geometry_graph)

    prototypes = {signature.client_id: signature.prototypes for signature in signatures}
    with (output_dir / f"prototypes_round_{round_id}.pkl").open("wb") as handle:
        pickle.dump(prototypes, handle)

    novelty_logger = CSVLogger(
        output_dir / f"novelty_scores_round_{round_id}.csv",
        fieldnames=metadata_fields + ["round", "client_id", "novelty_score"],
    )
    coverage_logger = CSVLogger(
        output_dir / f"coverage_deficit_round_{round_id}.csv",
        fieldnames=metadata_fields + ["round", "client_id", "coverage_deficit"],
    )
    risk_geo_logger = CSVLogger(
        output_dir / f"risk_geo_scores_round_{round_id}.csv",
        fieldnames=metadata_fields + ["round", "client_id", "risk_geo_score"],
    )
    label_breadth_logger = CSVLogger(
        output_dir / f"label_breadth_scores_round_{round_id}.csv",
        fieldnames=metadata_fields + ["round", "client_id", "label_breadth_score"],
    )
    feature_energy_logger = CSVLogger(
        output_dir / f"feature_energy_deficit_round_{round_id}.csv",
        fieldnames=metadata_fields + ["round", "client_id", "feature_energy_deficit"],
    )
    if risk_geo_scores is None:
        risk_geo_scores = compute_risk_geometry_scores(signatures, distance_matrix=distance_matrix)
    if label_breadth_scores is None:
        label_breadth_scores = compute_label_breadth_scores(signatures)
    if feature_energy_deficit_scores is None:
        feature_energy_deficit_scores = compute_feature_energy_deficit_scores(signatures)
    for idx, signature in enumerate(signatures):
        novelty_logger.log(
            {
                **metadata,
                "round": round_id,
                "client_id": signature.client_id,
                "novelty_score": float(novelty_scores[idx]),
            }
        )
        coverage_logger.log(
            {
                **metadata,
                "round": round_id,
                "client_id": signature.client_id,
                "coverage_deficit": float(coverage_deficit_scores[idx]),
            }
        )
        risk_geo_logger.log(
            {
                **metadata,
                "round": round_id,
                "client_id": signature.client_id,
                "risk_geo_score": float(risk_geo_scores[idx]),
            }
        )
        label_breadth_logger.log(
            {
                **metadata,
                "round": round_id,
                "client_id": signature.client_id,
                "label_breadth_score": float(label_breadth_scores[idx]),
            }
        )
        feature_energy_logger.log(
            {
                **metadata,
                "round": round_id,
                "client_id": signature.client_id,
                "feature_energy_deficit": float(feature_energy_deficit_scores[idx]),
            }
        )


def load_round_geometry_outputs(output_dir: str | Path, round_id: int) -> dict[str, Any]:
    """Load one round of the stable geometry interface."""
    output_dir = Path(output_dir)
    with (output_dir / f"client_signatures_round_{round_id}.pkl").open("rb") as handle:
        signatures = pickle.load(handle)
    with (output_dir / f"prototypes_round_{round_id}.pkl").open("rb") as handle:
        prototypes = pickle.load(handle)

    output = {
        "client_signatures": signatures,
        "d_geo": np.load(output_dir / f"d_geo_round_{round_id}.npy"),
        "geometry_graph": np.load(output_dir / f"geometry_graph_round_{round_id}.npy"),
        "novelty_scores": _read_score_csv(output_dir / f"novelty_scores_round_{round_id}.csv", "novelty_score"),
        "coverage_deficit": _read_score_csv(
            output_dir / f"coverage_deficit_round_{round_id}.csv",
            "coverage_deficit",
        ),
        "prototypes": prototypes,
    }
    risk_geo_path = output_dir / f"risk_geo_scores_round_{round_id}.csv"
    label_breadth_path = output_dir / f"label_breadth_scores_round_{round_id}.csv"
    feature_energy_path = output_dir / f"feature_energy_deficit_round_{round_id}.csv"
    if risk_geo_path.exists():
        output["risk_geo_scores"] = _read_score_csv(risk_geo_path, "risk_geo_score")
    else:
        scores = compute_risk_geometry_scores(signatures, distance_matrix=output["d_geo"])
        output["risk_geo_scores"] = _array_scores_by_client(signatures, scores)
    if label_breadth_path.exists():
        output["label_breadth_scores"] = _read_score_csv(label_breadth_path, "label_breadth_score")
    else:
        scores = compute_label_breadth_scores(signatures)
        output["label_breadth_scores"] = _array_scores_by_client(signatures, scores)
    if feature_energy_path.exists():
        output["feature_energy_deficit"] = _read_score_csv(feature_energy_path, "feature_energy_deficit")
    else:
        scores = compute_feature_energy_deficit_scores(signatures)
        output["feature_energy_deficit"] = _array_scores_by_client(signatures, scores)
    return output


def _read_score_csv(path: Path, score_key: str) -> dict[int, float]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {int(row["client_id"]): float(row[score_key]) for row in reader}


def _array_scores_by_client(signatures: list[ClientVisualSignature], scores: np.ndarray) -> dict[int, float]:
    return {int(signature.client_id): float(scores[idx]) for idx, signature in enumerate(signatures)}
