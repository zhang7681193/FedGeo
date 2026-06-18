from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METHOD_LABELS = {
    "local_mondrian": "Local/Mondrian",
    "uniform_expansion": "Uniform local expansion",
    "scarcity_expansion": "Calibration-scarcity expansion",
    "suspicious_local_expansion": "Suspicious-local expansion",
    "geometry_gated_suspicious_expansion": "Geometry-gated suspicious expansion",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate equal-set-size FedRisk conformal controls from exported artifacts."
    )
    parser.add_argument("--manifest", default="results/fedgeo_fedrisk_joint_tables/fedrisk_consumption_manifest_v2.csv")
    parser.add_argument("--output-dir", default="results/pami_revision_stats/fedrisk_equal_setsize")
    parser.add_argument("--paper-table", default="paper/pami_submission/tables/tab_fedrisk_equal_setsize.tex")
    parser.add_argument("--target-coverage", type=float, default=0.90)
    parser.add_argument("--dataset", default="PACS")
    parser.add_argument("--role", default="main_preferred")
    parser.add_argument(
        "--target-set-size-delta",
        type=float,
        default=0.2923,
        help="Mean-set-size increment matched to the reported RCT-Geo b=0.60 cost.",
    )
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
        geometry_dir = Path(row["geometry_dir"])
        round_id = int(row["round"])
        metrics = _evaluate_artifact(
            artifact,
            geometry_dir,
            round_id=round_id,
            target_coverage=args.target_coverage,
            target_set_size_delta=args.target_set_size_delta,
        )
        for method, values in metrics.items():
            out: dict[str, str | float] = {
                "dataset": row["dataset"],
                "fl_method": row["method"],
                "seed": row["seed"],
                "round": row["round"],
                "equal_setsize_method": method,
                "artifact": str(artifact),
            }
            out.update(values)
            per_artifact.append(out)

    summary = _summarize(per_artifact)
    _write_csv(output_dir / "fedrisk_equal_setsize_per_artifact.csv", per_artifact)
    _write_csv(output_dir / "fedrisk_equal_setsize_summary.csv", summary)
    _write_latex_table(Path(args.paper_table), summary, args.target_set_size_delta)
    print(f"Wrote FedRisk equal-set-size summary to {output_dir}")


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _evaluate_artifact(
    path: Path,
    geometry_dir: Path,
    *,
    round_id: int,
    target_coverage: float,
    target_set_size_delta: float,
) -> dict[str, dict[str, float]]:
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
    local_q = _local_thresholds(cal_scores, cal_client_ids, alpha, pooled_q)
    clients = sorted(int(client) for client in np.unique(test_client_ids))
    local_thresholds = np.asarray([local_q.get(client, pooled_q) for client in clients], dtype=np.float64)
    client_index = {client: idx for idx, client in enumerate(clients)}

    local_metrics = _prediction_metrics(
        test_probs,
        test_scores,
        test_client_ids,
        lambda client: local_q.get(int(client), pooled_q),
        target_coverage,
    )
    target_set_size = local_metrics["mean_set_size"] + target_set_size_delta

    cal_counts = _counts_by_client(cal_client_ids, clients)
    scarcity_scores = _normalize(np.max(cal_counts) - cal_counts)
    suspicious_scores = _normalize(np.maximum(0.0, pooled_q - local_thresholds))
    geometry_scores = _geometry_scores(geometry_dir, round_id, clients)
    targeted_scores = _normalize(suspicious_scores * (1.0 + geometry_scores))

    methods = {
        "local_mondrian": local_thresholds,
        "uniform_expansion": _match_set_size(
            local_thresholds,
            np.ones_like(local_thresholds),
            clients,
            client_index,
            test_probs,
            test_client_ids,
            target_set_size,
        ),
        "scarcity_expansion": _match_set_size(
            local_thresholds,
            scarcity_scores,
            clients,
            client_index,
            test_probs,
            test_client_ids,
            target_set_size,
        ),
        "suspicious_local_expansion": _match_set_size(
            local_thresholds,
            suspicious_scores,
            clients,
            client_index,
            test_probs,
            test_client_ids,
            target_set_size,
        ),
        "geometry_gated_suspicious_expansion": _match_set_size(
            local_thresholds,
            targeted_scores,
            clients,
            client_index,
            test_probs,
            test_client_ids,
            target_set_size,
        ),
    }

    out: dict[str, dict[str, float]] = {}
    for method, thresholds in methods.items():
        threshold_by_client = {client: float(thresholds[idx]) for idx, client in enumerate(clients)}
        values = _prediction_metrics(
            test_probs,
            test_scores,
            test_client_ids,
            lambda client, mapping=threshold_by_client: mapping.get(int(client), pooled_q),
            target_coverage,
        )
        values["target_set_size"] = float(target_set_size)
        values["worst_gap_reduction_vs_local"] = float(
            local_metrics["worst_client_coverage_gap"] - values["worst_client_coverage_gap"]
        )
        values["set_size_delta_vs_local"] = float(values["mean_set_size"] - local_metrics["mean_set_size"])
        out[method] = values
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 1.0
    level = min(1.0, math.ceil((scores.size + 1) * (1.0 - alpha)) / scores.size)
    ordered = np.sort(scores)
    index = min(scores.size - 1, max(0, math.ceil(level * scores.size) - 1))
    return float(ordered[index])


def _local_thresholds(scores: np.ndarray, client_ids: np.ndarray, alpha: float, fallback: float) -> dict[int, float]:
    thresholds: dict[int, float] = {}
    for client in np.unique(client_ids):
        mask = client_ids == client
        if int(mask.sum()) < 2:
            thresholds[int(client)] = fallback
        else:
            thresholds[int(client)] = _conformal_quantile(scores[mask], alpha)
    return thresholds


def _counts_by_client(client_ids: np.ndarray, clients: list[int]) -> np.ndarray:
    return np.asarray([float(np.sum(client_ids == client)) for client in clients], dtype=np.float64)


def _geometry_scores(geometry_dir: Path, round_id: int, clients: list[int]) -> np.ndarray:
    for name in ["risk_geo_scores", "coverage_deficit", "novelty_scores"]:
        path = geometry_dir / f"{name}_round_{round_id}.csv"
        if path.exists():
            scores = _read_client_score(path, clients)
            if np.any(np.isfinite(scores)):
                return _normalize(scores)
    return np.ones(len(clients), dtype=np.float64)


def _read_client_score(path: Path, clients: list[int]) -> np.ndarray:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return np.ones(len(clients), dtype=np.float64)
    score_columns = [col for col in rows[0].keys() if col not in {"method", "seed", "dataset", "heterogeneity", "round", "client_id"}]
    if not score_columns:
        return np.ones(len(clients), dtype=np.float64)
    score_col = score_columns[-1]
    by_client = {int(row["client_id"]): float(row[score_col]) for row in rows if row.get("client_id") not in {None, ""}}
    return np.asarray([by_client.get(client, 0.0) for client in clients], dtype=np.float64)


def _normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    scores = np.maximum(scores, 0.0)
    lo = float(np.min(scores)) if scores.size else 0.0
    hi = float(np.max(scores)) if scores.size else 0.0
    if hi - lo <= 1e-12:
        return np.ones_like(scores, dtype=np.float64)
    return (scores - lo) / (hi - lo)


def _match_set_size(
    base_thresholds: np.ndarray,
    weights: np.ndarray,
    clients: list[int],
    client_index: dict[int, int],
    probs: np.ndarray,
    client_ids: np.ndarray,
    target_set_size: float,
) -> np.ndarray:
    weights = _normalize(weights)
    if float(np.max(weights)) <= 1e-12:
        weights = np.ones_like(weights)
    low, high = 0.0, 1.0
    for _ in range(40):
        mid = (low + high) / 2.0
        candidate = np.minimum(1.0, base_thresholds + mid * weights)
        mean_size = _mean_set_size_for_thresholds(candidate, clients, client_index, probs, client_ids)
        if mean_size < target_set_size:
            low = mid
        else:
            high = mid
    return np.minimum(1.0, base_thresholds + high * weights)


def _mean_set_size_for_thresholds(
    thresholds: np.ndarray,
    clients: list[int],
    client_index: dict[int, int],
    probs: np.ndarray,
    client_ids: np.ndarray,
) -> float:
    per_sample = np.asarray([thresholds[client_index[int(client)]] for client in client_ids], dtype=np.float64)
    set_sizes = np.sum((1.0 - probs) <= per_sample[:, None] + 1e-12, axis=1)
    return float(np.mean(set_sizes))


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
        grouped[str(row["equal_setsize_method"])].append(row)
    metrics = [
        "mean_coverage",
        "worst_client_coverage",
        "worst_client_coverage_gap",
        "mean_set_size",
        "worst_gap_reduction_vs_local",
        "set_size_delta_vs_local",
    ]
    out = []
    for method in METHOD_LABELS:
        method_rows = grouped.get(method, [])
        item: dict[str, str | float] = {
            "equal_setsize_method": method,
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


def _write_latex_table(path: Path, summary: list[dict[str, str | float]], target_set_size_delta: float) -> None:
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrp{0.22\\linewidth}}",
        "\\toprule",
        "Equal-size control & Worst Gap & Gap Red. & Mean Cov. & Set Size & Role \\\\",
        "\\midrule",
    ]
    notes = {
        "local_mondrian": "unexpanded per-client threshold",
        "uniform_expansion": "same set-size cost without targeting",
        "scarcity_expansion": "targets small calibration subsets only",
        "suspicious_local_expansion": "targets suspiciously low local thresholds",
        "geometry_gated_suspicious_expansion": "uses FedGeo risk geometry as a gate on suspicious local thresholds",
    }
    for row in summary:
        method = str(row["equal_setsize_method"])
        lines.append(
            f"{METHOD_LABELS[method]} & {_fmt(row['worst_client_coverage_gap_mean'])} & "
            f"{_fmt(row['worst_gap_reduction_vs_local_mean'])} & {_fmt(row['mean_coverage_mean'])} & "
            f"{_fmt(row['mean_set_size_mean'])} & {notes[method]} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"% Mean-set-size delta matched to RCT-Geo b=0.60: {target_set_size_delta:.4f}.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: str | float) -> str:
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
