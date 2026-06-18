"""Diagnose label-skew risk confounding in CIFAR-like FedGeo runs."""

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

from fedgeo.diagnostics.metrics import partial_corr, pearson_corr
from fedgeo.geometry.novelty import compute_coverage_deficit_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose CIFAR label-skew risk signals.")
    parser.add_argument("run_dirs", nargs="+", type=str)
    parser.add_argument("--output", type=str, default="results/cifar10_label_skew_risk_diagnosis")
    args = parser.parse_args()

    rows = []
    for run_dir in [Path(path) for path in args.run_dirs]:
        rows.extend(_diagnose_run(run_dir))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "label_skew_risk_diagnostics.csv", rows)
    _write_report(output_dir / "label_skew_risk_diagnosis.md", rows, args.run_dirs)
    print(f"Wrote label-skew risk diagnosis to {output_dir}")


def _diagnose_run(run_dir: Path) -> list[dict[str, str | float]]:
    per_client = _read_csv(run_dir / "per_client_metrics.csv")
    diagnostics = {(int(row["round"])): row for row in _read_csv(run_dir / "diagnostics.csv")}
    if not per_client:
        return []
    by_round: dict[int, list[dict[str, str]]] = {}
    for row in per_client:
        by_round.setdefault(int(row["round"]), []).append(row)

    rows: list[dict[str, str | float]] = []
    for round_id, metric_rows in sorted(by_round.items()):
        signatures_path = run_dir / "geometry_outputs" / f"client_signatures_round_{round_id}.pkl"
        distance_path = run_dir / "geometry_outputs" / f"d_geo_round_{round_id}.npy"
        if not signatures_path.exists() or not distance_path.exists():
            continue
        with signatures_path.open("rb") as handle:
            signatures = pickle.load(handle)
        d_geo = np.load(distance_path)
        coverage_no_graph = compute_coverage_deficit_scores(signatures, d_geo, graph_weight=0.0)
        label_breadth = _label_breadth(signatures)
        risk_geo_score = 0.6 * _normalize(label_breadth) + 0.4 * _normalize(coverage_no_graph)

        ordered = sorted(metric_rows, key=lambda row: int(row["client_id"]))
        risk = _metric_array(ordered, "client_risk")
        mean_geo = _metric_array(ordered, "mean_geo_distance")
        label_support_risk = _metric_array(ordered, "label_support_risk")
        diag = diagnostics.get(round_id, {})
        rows.append(
            {
                "run_dir": str(run_dir),
                "seed": ordered[0].get("seed", ""),
                "round": round_id,
                "raw_geo_client_risk_corr": _float(diag.get("geo_client_risk_corr", "")),
                "raw_coverage_client_risk_corr": _float(diag.get("coverage_client_risk_corr", "")),
                "coverage_no_graph_client_risk_corr": pearson_corr(coverage_no_graph, risk),
                "label_breadth_client_risk_corr": pearson_corr(label_breadth, risk),
                "risk_geo_score_client_risk_corr": pearson_corr(risk_geo_score, risk),
                "geo_client_risk_partial_label_breadth_corr": partial_corr(mean_geo, risk, label_breadth),
                "coverage_no_graph_label_support_risk_corr": pearson_corr(coverage_no_graph, label_support_risk)
                if np.isfinite(label_support_risk).any()
                else 0.0,
            }
        )
    return rows


def _label_breadth(signatures) -> np.ndarray:
    scores = np.zeros(len(signatures), dtype=float)
    for idx, signature in enumerate(signatures):
        hist = signature.label_histogram.detach().cpu().numpy().astype(float)
        scores[idx] = float(np.mean(hist > 0)) if hist.size else 0.0
    return scores


def _metric_array(rows: list[dict[str, str]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        value = row.get(key, "")
        values.append(_float(value) if value != "" else np.nan)
    return np.asarray(values, dtype=float)


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    if max_val - min_val < 1e-12:
        return np.zeros_like(values)
    return (values - min_val) / (max_val - min_val)


def _write_report(path: Path, rows: list[dict[str, str | float]], run_dirs: list[str]) -> None:
    metric_keys = [
        "raw_geo_client_risk_corr",
        "raw_coverage_client_risk_corr",
        "coverage_no_graph_client_risk_corr",
        "label_breadth_client_risk_corr",
        "risk_geo_score_client_risk_corr",
        "geo_client_risk_partial_label_breadth_corr",
        "coverage_no_graph_label_support_risk_corr",
    ]
    lines = [
        "# CIFAR Label-Skew Risk Diagnosis",
        "",
        f"- Run dirs: `{', '.join(run_dirs)}`",
        f"- Rounds analyzed: `{len(rows)}`",
        "",
        "## Mean Signals",
        "",
    ]
    for key in metric_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        mean = float(np.mean(values)) if values.size else 0.0
        positive = int(np.sum(values > 0.0))
        lines.append(f"- {key}: `{mean:.4f}`; positive rounds `{positive}/{values.size}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "For label-skew CIFAR, graph isolation is a strong update-conflict signal but can be the wrong risk signal.",
            "Local client risk is confounded by label support breadth: broad-label clients are harder local tasks, while isolated narrow-label clients can be easier.",
            "Use graph novelty/d_geo for conflict, and use no-graph coverage plus label-breadth-controlled diagnostics for risk.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
