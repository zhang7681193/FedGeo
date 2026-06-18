"""Aggregate FedGeo method comparisons across multiple seed run roots."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METRICS = [
    "last_mean_eval_acc",
    "last_worst_client_acc",
    "last_worst_client_risk",
    "mean_update_conflict",
    "mean_geo_update_conflict_corr",
    "mean_geo_client_risk_corr",
    "mean_coverage_client_risk_corr",
    "mean_geo_label_support_risk_corr",
    "mean_coverage_label_support_risk_corr",
    "mean_risk_geo_score_client_risk_corr",
    "mean_geo_risk_partial_label_complexity_corr",
    "mean_coverage_risk_partial_label_complexity_corr",
    "mean_comm_fraction",
    "mean_active_fraction",
    "mean_active_coverage_fraction",
    "mean_sent_to_active_ratio",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize FedGeo comparisons across seeds.")
    parser.add_argument("run_roots", nargs="+", type=str, help="Run roots containing method_comparison.csv.")
    parser.add_argument("--output", type=str, default=None, help="Output directory for multi-seed summary.")
    args = parser.parse_args()

    run_roots = [Path(path) for path in args.run_roots]
    rows = []
    for run_root in run_roots:
        comparison_path = run_root / "method_comparison.csv"
        if not comparison_path.exists():
            raise SystemExit(f"Missing {comparison_path}; run summarize_experiments.py first.")
        rows.extend(_read_csv(comparison_path))
    rows = _deduplicate_method_seed_rows(rows)

    output_dir = Path(args.output) if args.output else _default_output_dir(run_roots)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = _summarize(rows)
    _write_csv(output_dir / "multiseed_method_summary.csv", summary_rows)
    _write_report(output_dir / "multiseed_report.md", summary_rows, run_roots)
    print(f"Wrote multi-seed summary to {output_dir}")


def _deduplicate_method_seed_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep one complete row per method/seed when stale backups leaked into inputs."""
    chosen: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row.get("method", ""), row.get("seed", ""))
        current = chosen.get(key)
        if current is None or _float(row.get("rounds", "")) > _float(current.get("rounds", "")):
            chosen[key] = row
    return list(chosen.values())


def _summarize(rows: list[dict[str, str]]) -> list[dict[str, str | float]]:
    by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)

    summary_rows = []
    for method, method_rows in sorted(by_method.items()):
        out: dict[str, str | float] = {
            "method": method,
            "seeds": ",".join(sorted(row.get("seed", "") for row in method_rows)),
            "num_seeds": len(method_rows),
            "support_fraction": _support_fraction(method_rows),
        }
        for metric in METRICS:
            values = [_float(row.get(metric, "")) for row in method_rows]
            values = [value for value in values if np.isfinite(value)]
            out[f"{metric}_mean"] = float(np.mean(values)) if values else 0.0
            out[f"{metric}_std"] = float(np.std(values)) if values else 0.0
        summary_rows.append(out)
    return summary_rows


def _write_report(path: Path, rows: list[dict[str, str | float]], run_roots: list[Path]) -> None:
    strongest_conflict = max(rows, key=lambda row: float(row["mean_geo_update_conflict_corr_mean"]))
    strongest_risk = max(
        rows,
        key=lambda row: max(
            float(row["mean_geo_client_risk_corr_mean"]),
            float(row["mean_coverage_client_risk_corr_mean"]),
            float(row["mean_risk_geo_score_client_risk_corr_mean"]),
        ),
    )
    lowest_conflict = min(rows, key=lambda row: float(row["mean_update_conflict_mean"]))
    lowest_risk = min(rows, key=lambda row: float(row["last_worst_client_risk_mean"]))
    supportive_methods = sum(float(row["support_fraction"]) + 1e-9 >= (2.0 / 3.0) for row in rows)
    seed_counts = [int(row["num_seeds"]) for row in rows]
    min_num_seeds = min(seed_counts)
    max_num_seeds = max(seed_counts)
    mean_geo_conflict = float(np.mean([float(row["mean_geo_update_conflict_corr_mean"]) for row in rows]))
    mean_geo_risk = float(np.mean([float(row["mean_geo_client_risk_corr_mean"]) for row in rows]))
    mean_coverage_risk = float(np.mean([float(row["mean_coverage_client_risk_corr_mean"]) for row in rows]))
    mean_geo_label_support_risk = float(
        np.mean([float(row["mean_geo_label_support_risk_corr_mean"]) for row in rows])
    )
    mean_coverage_label_support_risk = float(
        np.mean([float(row["mean_coverage_label_support_risk_corr_mean"]) for row in rows])
    )
    mean_risk_geo_score_risk = float(
        np.mean([float(row["mean_risk_geo_score_client_risk_corr_mean"]) for row in rows])
    )
    mean_geo_risk_partial = float(
        np.mean([float(row["mean_geo_risk_partial_label_complexity_corr_mean"]) for row in rows])
    )
    mean_coverage_risk_partial = float(
        np.mean([float(row["mean_coverage_risk_partial_label_complexity_corr_mean"]) for row in rows])
    )

    lines = [
        "# FedGeo Multi-Seed Report",
        "",
        f"- Run roots: `{', '.join(str(root) for root in run_roots)}`",
        f"- Methods: `{len(rows)}`",
        f"- Supportive methods across seeds: `{supportive_methods}/{len(rows)}`",
        f"- Mean d_geo/conflict corr across methods: `{mean_geo_conflict:.4f}`",
        f"- Mean d_geo/risk corr across methods: `{mean_geo_risk:.4f}`",
        f"- Mean coverage/risk corr across methods: `{mean_coverage_risk:.4f}`",
        f"- Mean d_geo/label-support risk corr across methods: `{mean_geo_label_support_risk:.4f}`",
        f"- Mean coverage/label-support risk corr across methods: `{mean_coverage_label_support_risk:.4f}`",
        f"- Mean risk-geo score/risk corr across methods: `{mean_risk_geo_score_risk:.4f}`",
        f"- Mean d_geo/risk partial label-complexity corr across methods: `{mean_geo_risk_partial:.4f}`",
        f"- Mean coverage/risk partial label-complexity corr across methods: `{mean_coverage_risk_partial:.4f}`",
        f"- Strongest geometry-conflict evidence: `{strongest_conflict['method']}`",
        f"- Strongest geometry-risk evidence: `{strongest_risk['method']}`",
        f"- Lowest update conflict: `{lowest_conflict['method']}`",
        f"- Lowest worst-client risk: `{lowest_risk['method']}`",
        "",
        "## Does This Support The Idea?",
        "",
        _idea_statement(
            rows,
            mean_geo_conflict,
            mean_geo_risk,
            mean_coverage_risk,
            mean_risk_geo_score_risk,
            supportive_methods,
            min_num_seeds,
            max_num_seeds,
        ),
        "",
        "## Method Summary",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"### {row['method']}",
                "",
                f"- Seeds: `{row['seeds']}`",
                f"- Support fraction: `{float(row['support_fraction']):.2f}`",
                f"- Mean update conflict: `{float(row['mean_update_conflict_mean']):.4f} +/- {float(row['mean_update_conflict_std']):.4f}`",
                f"- Mean d_geo/conflict corr: `{float(row['mean_geo_update_conflict_corr_mean']):.4f} +/- {float(row['mean_geo_update_conflict_corr_std']):.4f}`",
                f"- Mean d_geo/risk corr: `{float(row['mean_geo_client_risk_corr_mean']):.4f} +/- {float(row['mean_geo_client_risk_corr_std']):.4f}`",
                f"- Mean coverage/risk corr: `{float(row['mean_coverage_client_risk_corr_mean']):.4f} +/- {float(row['mean_coverage_client_risk_corr_std']):.4f}`",
                f"- Mean d_geo/label-support risk corr: `{float(row['mean_geo_label_support_risk_corr_mean']):.4f} +/- {float(row['mean_geo_label_support_risk_corr_std']):.4f}`",
                f"- Mean coverage/label-support risk corr: `{float(row['mean_coverage_label_support_risk_corr_mean']):.4f} +/- {float(row['mean_coverage_label_support_risk_corr_std']):.4f}`",
                f"- Mean risk-geo score/risk corr: `{float(row['mean_risk_geo_score_client_risk_corr_mean']):.4f} +/- {float(row['mean_risk_geo_score_client_risk_corr_std']):.4f}`",
                f"- Mean d_geo/risk partial label-complexity corr: `{float(row['mean_geo_risk_partial_label_complexity_corr_mean']):.4f} +/- {float(row['mean_geo_risk_partial_label_complexity_corr_std']):.4f}`",
                f"- Mean coverage/risk partial label-complexity corr: `{float(row['mean_coverage_risk_partial_label_complexity_corr_mean']):.4f} +/- {float(row['mean_coverage_risk_partial_label_complexity_corr_std']):.4f}`",
                f"- Mean communication fraction: `{float(row['mean_comm_fraction_mean']):.4f}`",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _idea_statement(
    rows: list[dict[str, str | float]],
    mean_geo_conflict: float,
    mean_geo_risk: float,
    mean_coverage_risk: float,
    mean_risk_geo_score_risk: float,
    supportive_methods: int,
    min_num_seeds: int,
    max_num_seeds: int,
) -> str:
    if min_num_seeds >= 3:
        seed_note = "This has at least three seeds, so it is a reasonable diagnostic robustness check."
    elif max_num_seeds >= 3:
        seed_note = (
            f"Some methods have only {min_num_seeds} seed(s), but at least one core comparison has "
            f"{max_num_seeds} seeds; treat single-seed method rows as preliminary."
        )
    else:
        seed_note = (
            f"This has only {min_num_seeds} seed(s), so treat it as preliminary and continue to "
            "seed=0,1,2 when feasible."
        )
    mean_effective_risk = max(mean_geo_risk, mean_coverage_risk, mean_risk_geo_score_risk)
    if supportive_methods >= max(1, int(np.ceil(0.7 * len(rows)))) and (
        mean_geo_conflict > 0.2 or mean_effective_risk > 0.3
    ):
        return (
            "Yes. Across seeds, the evidence supports the FedGeo diagnostic idea: "
            f"geometry-conflict correlation is positive on average ({mean_geo_conflict:.3f}), "
            f"the strongest geometry-risk signal is positive ({mean_effective_risk:.3f}), and "
            f"risk-oriented geometry correlation is {mean_risk_geo_score_risk:.3f}. {seed_note} "
            "A final paper claim still needs larger runs, datasets, and baselines."
        )
    if mean_geo_conflict > 0.2 and mean_geo_risk > 0:
        return (
            "Partially. Geometry consistently predicts update conflict, while risk evidence is weaker. "
            "Run larger/debug-full experiments before claiming method-level robustness."
        )
    return (
        "Not yet. The multi-seed micro run does not provide stable support; inspect seeds and run a stronger setup."
    )


def _support_fraction(rows: list[dict[str, str]]) -> float:
    if not rows:
        return 0.0
    supportive = sum(row.get("overall_support") in {"preliminary_support", "partial_support"} for row in rows)
    return supportive / len(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _default_output_dir(run_roots: list[Path]) -> Path:
    parent = run_roots[0].parent
    names = [root.name for root in run_roots]
    prefix = _common_prefix(names).rstrip("_-") or "multiseed"
    return parent / f"{prefix}_multiseed"


def _common_prefix(names: list[str]) -> str:
    if not names:
        return "multiseed"
    prefix = names[0]
    for name in names[1:]:
        while not name.startswith(prefix) and prefix:
            prefix = prefix[:-1]
    return prefix


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
