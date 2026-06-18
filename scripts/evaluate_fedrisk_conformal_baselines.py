from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METHOD_LABELS = {
    "pooled": "Pooled conformal",
    "client_balanced": "Client-balanced pooled",
    "local_mondrian": "Local/Mondrian client",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate simple FedRisk conformal baselines from exported artifacts.")
    parser.add_argument("--manifest", default="results/fedgeo_fedrisk_joint_tables/fedrisk_consumption_manifest_v2.csv")
    parser.add_argument("--output-dir", default="results/pami_revision_stats/fedrisk_conformal_baselines")
    parser.add_argument("--paper-table", default="paper/pami_submission/tables/tab_fedrisk_baselines.tex")
    parser.add_argument("--target-coverage", type=float, default=0.90)
    parser.add_argument("--dataset", default="PACS")
    parser.add_argument("--role", default="main_preferred")
    args = parser.parse_args()

    manifest = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_manifest(manifest)
    selected = [
        row
        for row in rows
        if row.get("dataset") == args.dataset
        and row.get("role") == args.role
        and row.get("artifact_exists") == "True"
        and Path(row.get("fedrisk_artifact", "")).exists()
    ]
    if not selected:
        raise SystemExit(f"No matching artifacts in {manifest} for dataset={args.dataset}, role={args.role}")

    per_artifact: list[dict[str, str | float]] = []
    for row in selected:
        artifact = Path(row["fedrisk_artifact"])
        metrics = _evaluate_artifact(artifact, target_coverage=args.target_coverage)
        for method, values in metrics.items():
            out = {
                "dataset": row["dataset"],
                "fl_method": row["method"],
                "seed": row["seed"],
                "round": row["round"],
                "conformal_method": method,
                "artifact": str(artifact),
            }
            out.update(values)
            per_artifact.append(out)

    summary = _summarize(per_artifact)
    _write_csv(output_dir / "fedrisk_conformal_baselines_per_artifact.csv", per_artifact)
    _write_csv(output_dir / "fedrisk_conformal_baselines_summary.csv", summary)
    _write_latex_table(Path(args.paper_table), summary, args.dataset, args.role, args.target_coverage)
    print(f"Wrote FedRisk conformal baseline summary to {output_dir}")


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _evaluate_artifact(path: Path, target_coverage: float) -> dict[str, dict[str, float]]:
    data = np.load(path)
    cal_logits = np.asarray(data["cal_logits"], dtype=np.float64)
    cal_labels = np.asarray(data["cal_labels"], dtype=np.int64)
    cal_client_ids = np.asarray(data["cal_client_ids"], dtype=np.int64)
    test_logits = np.asarray(data["test_logits"], dtype=np.float64)
    test_labels = np.asarray(data["test_labels"], dtype=np.int64)
    test_client_ids = np.asarray(data["test_client_ids"], dtype=np.int64)

    cal_probs = _softmax(cal_logits)
    test_probs = _softmax(test_logits)
    cal_scores = 1.0 - cal_probs[np.arange(len(cal_labels)), cal_labels]
    test_scores = 1.0 - test_probs[np.arange(len(test_labels)), test_labels]
    alpha = 1.0 - target_coverage

    pooled_q = _conformal_quantile(cal_scores, alpha)
    balanced_q = _conformal_quantile(cal_scores, alpha, _client_balanced_weights(cal_client_ids))
    local_q = _local_thresholds(cal_scores, cal_client_ids, alpha, pooled_q)

    return {
        "pooled": _prediction_metrics(test_probs, test_scores, test_client_ids, lambda client: pooled_q, target_coverage),
        "client_balanced": _prediction_metrics(test_probs, test_scores, test_client_ids, lambda client: balanced_q, target_coverage),
        "local_mondrian": _prediction_metrics(
            test_probs,
            test_scores,
            test_client_ids,
            lambda client: local_q.get(int(client), pooled_q),
            target_coverage,
        ),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _conformal_quantile(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 1.0
    level = min(1.0, math.ceil((scores.size + 1) * (1.0 - alpha)) / scores.size)
    if weights is None:
        ordered = np.sort(scores)
        index = min(scores.size - 1, max(0, math.ceil(level * scores.size) - 1))
        return float(ordered[index])
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.maximum(weights, 0.0)
    if float(weights.sum()) <= 0.0:
        return _conformal_quantile(scores, alpha)
    order = np.argsort(scores)
    ordered_scores = scores[order]
    ordered_weights = weights[order] / float(weights.sum())
    cumulative = np.cumsum(ordered_weights)
    index = int(np.searchsorted(cumulative, level, side="left"))
    index = min(len(ordered_scores) - 1, index)
    return float(ordered_scores[index])


def _client_balanced_weights(client_ids: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(client_ids, return_counts=True)
    count_by_client = {int(client): int(count) for client, count in zip(unique, counts)}
    return np.asarray([1.0 / count_by_client[int(client)] for client in client_ids], dtype=np.float64)


def _local_thresholds(scores: np.ndarray, client_ids: np.ndarray, alpha: float, fallback: float) -> dict[int, float]:
    thresholds: dict[int, float] = {}
    for client in np.unique(client_ids):
        mask = client_ids == client
        if int(mask.sum()) < 2:
            thresholds[int(client)] = fallback
        else:
            thresholds[int(client)] = _conformal_quantile(scores[mask], alpha)
    return thresholds


def _prediction_metrics(
    probs: np.ndarray,
    true_scores: np.ndarray,
    client_ids: np.ndarray,
    threshold_fn,
    target_coverage: float,
) -> dict[str, float]:
    thresholds = np.asarray([threshold_fn(client) for client in client_ids], dtype=np.float64)
    covered = true_scores <= thresholds + 1e-12
    set_sizes = np.sum((1.0 - probs) <= thresholds[:, None] + 1e-12, axis=1)

    client_coverages = []
    client_set_sizes = []
    for client in np.unique(client_ids):
        mask = client_ids == client
        client_coverages.append(float(np.mean(covered[mask])))
        client_set_sizes.append(float(np.mean(set_sizes[mask])))
    worst_coverage = min(client_coverages) if client_coverages else 0.0
    worst_gap = max(0.0, target_coverage - worst_coverage)
    return {
        "mean_coverage": float(np.mean(covered)),
        "worst_client_coverage": float(worst_coverage),
        "worst_client_coverage_gap": float(worst_gap),
        "mean_set_size": float(np.mean(set_sizes)),
        "max_client_set_size": float(max(client_set_sizes) if client_set_sizes else 0.0),
        "num_clients": float(len(client_coverages)),
    }


def _summarize(rows: list[dict[str, str | float]]) -> list[dict[str, str | float]]:
    grouped: dict[str, list[dict[str, str | float]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["conformal_method"])].append(row)
    metrics = [
        "mean_coverage",
        "worst_client_coverage",
        "worst_client_coverage_gap",
        "mean_set_size",
        "max_client_set_size",
    ]
    out = []
    for method in ["pooled", "client_balanced", "local_mondrian"]:
        method_rows = grouped.get(method, [])
        item: dict[str, str | float] = {
            "conformal_method": method,
            "num_artifacts": len(method_rows),
        }
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in method_rows], dtype=np.float64)
            item[f"{metric}_mean"] = float(np.mean(values)) if values.size else 0.0
            item[f"{metric}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        out.append(item)
    return out


def _write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_latex_table(path: Path, summary: list[dict[str, str | float]], dataset: str, role: str, target_coverage: float) -> None:
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrp{0.24\\linewidth}}",
        "\\toprule",
        "Baseline & Mean Cov. & Worst Cov. & Worst Gap & Set Size & Role \\\\",
        "\\midrule",
    ]
    notes = {
        "pooled": "global threshold; tests average calibration hiding client failures",
        "client_balanced": "pooled threshold with equal client mass",
        "local_mondrian": "per-client threshold; numeric reference for RCT-Geo deltas",
    }
    for row in summary:
        method = str(row["conformal_method"])
        lines.append(
            f"{METHOD_LABELS[method]} & {_fmt(row['mean_coverage_mean'])} & "
            f"{_fmt(row['worst_client_coverage_mean'])} & {_fmt(row['worst_client_coverage_gap_mean'])} & "
            f"{_fmt(row['mean_set_size_mean'])} & {notes[method]} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"% Generated from {dataset} {role} artifacts at target coverage {target_coverage:.2f}.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: str | float) -> str:
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
