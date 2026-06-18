"""PAMI-oriented statistical summaries for FedGeo method comparisons."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = [
    "last_mean_eval_acc",
    "last_worst_client_acc",
    "last_worst_client_risk",
    "mean_update_conflict",
    "mean_geo_update_conflict_corr",
    "mean_geo_client_risk_corr",
    "mean_coverage_client_risk_corr",
    "mean_risk_geo_score_client_risk_corr",
    "mean_comm_fraction",
    "mean_active_coverage_fraction",
]


LOWER_IS_BETTER = {
    "last_worst_client_risk",
    "mean_update_conflict",
    "mean_comm_fraction",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create PAMI revision statistics from seed comparison CSVs.")
    parser.add_argument("comparison_csvs", nargs="+", help="method_comparison.csv paths or run roots containing one.")
    parser.add_argument("--baseline", default="fedavg", help="Baseline method for delta and paired tests.")
    parser.add_argument("--target", default="fedgeo_full", help="Primary method for focused paired tests.")
    parser.add_argument("--output", default=None, help="Output directory.")
    args = parser.parse_args()

    paths = [_resolve_csv(Path(path)) for path in args.comparison_csvs]
    rows = []
    for path in paths:
        rows.extend(_read_csv(path))
    if not rows:
        raise SystemExit("No comparison rows found.")

    output_dir = Path(args.output) if args.output else Path("results") / "pami_revision_stats"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = _summary_rows(rows, args.baseline)
    paired_rows = _paired_rows(rows, args.baseline, args.target)
    corr_rows = _correlation_rows(rows)
    _write_csv(output_dir / "method_summary_with_ci.csv", summary_rows)
    _write_csv(output_dir / "paired_tests_vs_baseline.csv", paired_rows)
    _write_csv(output_dir / "geometry_correlation_summary.csv", corr_rows)
    _write_report(output_dir / "pami_stats_report.md", summary_rows, paired_rows, corr_rows, args.baseline, args.target)
    print(f"Wrote PAMI stats to {output_dir}")


def _resolve_csv(path: Path) -> Path:
    if path.is_dir():
        path = path / "method_comparison.csv"
    if not path.exists():
        raise SystemExit(f"Missing comparison CSV: {path}")
    return path


def _summary_rows(rows: list[dict[str, str]], baseline: str) -> list[dict[str, str | float]]:
    grouped = _group(rows)
    baseline_by_dataset = {
        dataset: method_rows
        for (dataset, method), method_rows in grouped.items()
        if method == baseline
    }
    out = []
    for (dataset, method), method_rows in sorted(grouped.items()):
        row: dict[str, str | float] = {
            "dataset": dataset,
            "method": method,
            "num_seeds": len(method_rows),
            "seeds": ",".join(sorted(str(r.get("seed", "")) for r in method_rows)),
        }
        for metric in METRICS:
            values = _values(method_rows, metric)
            mean, std, ci95 = _mean_std_ci(values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = ci95
            base_rows = baseline_by_dataset.get(dataset, [])
            base_values = _values(base_rows, metric)
            row[f"{metric}_delta_vs_{baseline}"] = mean - float(np.mean(base_values)) if base_values else 0.0
        out.append(row)
    return out


def _paired_rows(rows: list[dict[str, str]], baseline: str, target: str) -> list[dict[str, str | float]]:
    by_dataset_method_seed: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        by_dataset_method_seed[(row.get("dataset", ""), row.get("method", ""), row.get("seed", ""))] = row
    datasets = sorted({row.get("dataset", "") for row in rows})
    out = []
    for dataset in datasets:
        seeds = sorted(
            {
                seed
                for ds, method, seed in by_dataset_method_seed
                if ds == dataset and method in {baseline, target}
            }
        )
        for metric in METRICS:
            diffs = []
            for seed in seeds:
                base = by_dataset_method_seed.get((dataset, baseline, seed))
                tgt = by_dataset_method_seed.get((dataset, target, seed))
                if base is None or tgt is None:
                    continue
                diff = _float(tgt.get(metric, "")) - _float(base.get(metric, ""))
                if math.isfinite(diff):
                    diffs.append(diff)
            mean, std, ci95 = _mean_std_ci(diffs)
            p_value = _sign_flip_pvalue(diffs)
            direction = "lower" if metric in LOWER_IS_BETTER else "higher"
            out.append(
                {
                    "dataset": dataset,
                    "target": target,
                    "baseline": baseline,
                    "metric": metric,
                    "preferred_direction": direction,
                    "num_pairs": len(diffs),
                    "mean_delta": mean,
                    "std_delta": std,
                    "ci95_delta": ci95,
                    "sign_flip_p": p_value,
                }
            )
    return out


def _correlation_rows(rows: list[dict[str, str]]) -> list[dict[str, str | float]]:
    grouped = _group(rows)
    corr_metrics = [
        "mean_geo_update_conflict_corr",
        "mean_geo_client_risk_corr",
        "mean_coverage_client_risk_corr",
        "mean_risk_geo_score_client_risk_corr",
    ]
    out = []
    for (dataset, method), method_rows in sorted(grouped.items()):
        for metric in corr_metrics:
            values = _values(method_rows, metric)
            mean, std, ci95 = _mean_std_ci(values)
            out.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "metric": metric,
                    "num_seeds": len(values),
                    "mean": mean,
                    "std": std,
                    "ci95": ci95,
                    "positive_fraction": float(np.mean([value > 0 for value in values])) if values else 0.0,
                }
            )
    return out


def _write_report(
    path: Path,
    summary_rows: list[dict[str, str | float]],
    paired_rows: list[dict[str, str | float]],
    corr_rows: list[dict[str, str | float]],
    baseline: str,
    target: str,
) -> None:
    lines = [
        "# PAMI Revision Statistical Report",
        "",
        f"- Baseline: `{baseline}`",
        f"- Target: `{target}`",
        "",
        "## Focused Paired Tests",
        "",
        "| Dataset | Metric | Pairs | Mean delta | 95% CI | Sign-flip p | Preferred |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    focus_metrics = {"last_mean_eval_acc", "last_worst_client_acc", "last_worst_client_risk", "mean_update_conflict"}
    for row in paired_rows:
        if row["metric"] not in focus_metrics:
            continue
        lines.append(
            "| {dataset} | {metric} | {num_pairs} | {mean_delta:.4f} | {ci95_delta:.4f} | {sign_flip_p:.4f} | {preferred_direction} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Geometry Correlation Stability",
            "",
            "| Dataset | Method | Metric | Seeds | Mean | 95% CI | Positive fraction |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in corr_rows:
        lines.append(
            "| {dataset} | {method} | {metric} | {num_seeds} | {mean:.4f} | {ci95:.4f} | {positive_fraction:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation Guardrail",
            "",
            "Use this report to decide whether a claim is statistically stable enough for the main paper. "
            "With three seeds, sign-flip tests are coarse; five or more seeds should be preferred before final PAMI submission.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _group(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("dataset", ""), row.get("method", ""))].append(row)
    return grouped


def _values(rows: list[dict[str, str]], key: str) -> list[float]:
    values = [_float(row.get(key, "")) for row in rows]
    return [value for value in values if math.isfinite(value)]


def _mean_std_ci(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, std, ci95


def _sign_flip_pvalue(diffs: list[float]) -> float:
    diffs = [diff for diff in diffs if abs(diff) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0
    observed = abs(float(np.mean(diffs)))
    count = 0
    total = 2**n
    values = np.asarray(diffs, dtype=float)
    for mask in range(total):
        signs = np.asarray([1.0 if (mask >> bit) & 1 else -1.0 for bit in range(n)], dtype=float)
        if abs(float(np.mean(values * signs))) >= observed - 1e-12:
            count += 1
    return float(count / total)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _float(value: str | float | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
