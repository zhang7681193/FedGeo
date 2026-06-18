"""Refresh coverage deficit diagnostics for an existing FedGeo run."""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.diagnostics import generate_hypothesis_report, pearson_corr
from fedgeo.geometry.novelty import compute_coverage_deficit_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh coverage deficit for a FedGeo run.")
    parser.add_argument("run_dir", type=str)
    parser.add_argument("--graph-weight", type=float, default=0.75)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    rounds = _discover_rounds(run_dir)
    coverage_by_round = _compute_round_coverage(run_dir, rounds, args.graph_weight)
    _write_coverage_outputs(run_dir, coverage_by_round)
    _update_per_client_metrics(run_dir, coverage_by_round)
    _update_diagnostics(run_dir, coverage_by_round)
    _update_metrics(run_dir, coverage_by_round)
    result = generate_hypothesis_report(run_dir)
    print(result)


def _discover_rounds(run_dir: Path) -> list[int]:
    output_dir = run_dir / "geometry_outputs"
    rounds = []
    for path in output_dir.glob("client_signatures_round_*.pkl"):
        rounds.append(int(path.stem.split("_")[-1]))
    return sorted(rounds)


def _compute_round_coverage(run_dir: Path, rounds: list[int], graph_weight: float) -> dict[int, dict[int, float]]:
    output_dir = run_dir / "geometry_outputs"
    coverage_by_round: dict[int, dict[int, float]] = {}
    for round_id in rounds:
        with (output_dir / f"client_signatures_round_{round_id}.pkl").open("rb") as handle:
            signatures = pickle.load(handle)
        distance_matrix = np.load(output_dir / f"d_geo_round_{round_id}.npy")
        coverage = compute_coverage_deficit_scores(
            signatures,
            distance_matrix=distance_matrix,
            graph_weight=graph_weight,
        )
        coverage_by_round[round_id] = {
            int(signature.client_id): float(coverage[idx]) for idx, signature in enumerate(signatures)
        }
    return coverage_by_round


def _write_coverage_outputs(run_dir: Path, coverage_by_round: dict[int, dict[int, float]]) -> None:
    output_dir = run_dir / "geometry_outputs"
    metadata = _metadata_from_metrics(run_dir)
    fieldnames = ["method", "seed", "dataset", "heterogeneity", "round", "client_id", "coverage_deficit"]
    for round_id, values in coverage_by_round.items():
        with (output_dir / f"coverage_deficit_round_{round_id}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for client_id, score in sorted(values.items()):
                writer.writerow({**metadata, "round": round_id, "client_id": client_id, "coverage_deficit": score})


def _update_per_client_metrics(run_dir: Path, coverage_by_round: dict[int, dict[int, float]]) -> None:
    path = run_dir / "per_client_metrics.csv"
    rows, fieldnames = _read_rows(path)
    for row in rows:
        round_id = int(row["round"])
        client_id = int(row["client_id"])
        if round_id in coverage_by_round and client_id in coverage_by_round[round_id]:
            row["coverage_deficit"] = str(coverage_by_round[round_id][client_id])
    _write_rows(path, rows, fieldnames)


def _update_diagnostics(run_dir: Path, coverage_by_round: dict[int, dict[int, float]]) -> None:
    path = run_dir / "diagnostics.csv"
    rows, fieldnames = _read_rows(path)
    risk_by_round = _risk_by_round(run_dir, "client_risk")
    label_support_risk_by_round = _risk_by_round(run_dir, "label_support_risk")
    for row in rows:
        round_id = int(row["round"])
        if round_id not in coverage_by_round:
            continue
        ordered_clients = sorted(coverage_by_round[round_id])
        coverage = np.asarray([coverage_by_round[round_id][client_id] for client_id in ordered_clients], dtype=float)
        risks = np.asarray([risk_by_round.get(round_id, {}).get(client_id, 0.0) for client_id in ordered_clients], dtype=float)
        row["coverage_client_risk_corr"] = str(pearson_corr(coverage, risks))
        if "coverage_label_support_risk_corr" in fieldnames:
            label_support_risks = np.asarray(
                [label_support_risk_by_round.get(round_id, {}).get(client_id, 0.0) for client_id in ordered_clients],
                dtype=float,
            )
            row["coverage_label_support_risk_corr"] = str(pearson_corr(coverage, label_support_risks))
        row["mean_coverage_deficit"] = str(float(np.mean(coverage)))
    _write_rows(path, rows, fieldnames)


def _update_metrics(run_dir: Path, coverage_by_round: dict[int, dict[int, float]]) -> None:
    path = run_dir / "metrics.csv"
    rows, fieldnames = _read_rows(path)
    for row in rows:
        round_id = int(row["round"])
        if round_id in coverage_by_round:
            row["mean_coverage_deficit"] = str(float(np.mean(list(coverage_by_round[round_id].values()))))
    _write_rows(path, rows, fieldnames)


def _risk_by_round(run_dir: Path, risk_key: str) -> dict[int, dict[int, float]]:
    path = run_dir / "per_client_metrics.csv"
    rows, _fieldnames = _read_rows(path)
    risks: dict[int, dict[int, float]] = {}
    for row in rows:
        if row.get(risk_key, "") == "":
            continue
        risks.setdefault(int(row["round"]), {})[int(row["client_id"])] = float(row[risk_key])
    return risks


def _metadata_from_metrics(run_dir: Path) -> dict[str, str]:
    rows, _fieldnames = _read_rows(run_dir / "metrics.csv")
    if not rows:
        return {"method": "", "seed": "", "dataset": "", "heterogeneity": ""}
    first = rows[0]
    return {
        "method": first.get("method", ""),
        "seed": first.get("seed", ""),
        "dataset": first.get("dataset", ""),
        "heterogeneity": first.get("heterogeneity", ""),
    }


def _read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def _write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
