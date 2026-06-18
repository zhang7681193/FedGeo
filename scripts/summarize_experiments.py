"""Summarize and compare multiple FedGeo method run directories."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SKIP_DIR_MARKERS = ("incomplete", "backup", "tmp")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize FedGeo method comparisons.")
    parser.add_argument("run_root", type=str, help="Run root or single run directory.")
    args = parser.parse_args()
    run_root = Path(args.run_root)
    run_dirs = _discover_run_dirs(run_root)
    rows = [_summarize_run(run_dir) for run_dir in run_dirs]
    rows = [row for row in rows if row]
    if not rows:
        raise SystemExit(f"No method runs found under {run_root}")
    _write_comparison(run_root, rows)
    _write_report(run_root, rows)
    print(f"Wrote comparison for {len(rows)} method runs under {run_root}")


def _discover_run_dirs(run_root: Path) -> list[Path]:
    run_dirs = []
    if (run_root / "metrics.csv").exists():
        run_dirs.append(run_root)
    run_dirs.extend(
        sorted(
            path
            for path in run_root.iterdir()
            if path.is_dir() and (path / "metrics.csv").exists() and not _is_skipped_dir(path)
        )
    )
    return run_dirs


def _is_skipped_dir(path: Path) -> bool:
    name = path.name.lower()
    return any(marker in name for marker in SKIP_DIR_MARKERS)


def _summarize_run(run_dir: Path) -> dict[str, str | float] | None:
    metrics = _read_csv(run_dir / "metrics.csv")
    diagnostics = _read_csv(run_dir / "diagnostics.csv")
    hypothesis = _read_csv(run_dir / "hypothesis_summary.csv")
    if not metrics:
        return None
    last = metrics[-1]
    method = last.get("method", run_dir.name)
    support = hypothesis[0].get("overall_support", "unavailable") if hypothesis else "unavailable"
    coverage_rows = [row for row in hypothesis if row.get("target") == "minority_or_coverage_risk"]
    label_support_rows = [row for row in hypothesis if row.get("target") == "label_support_risk"]
    coverage_label_support_rows = [row for row in hypothesis if row.get("target") == "coverage_label_support_risk"]
    update_rows = [row for row in hypothesis if row.get("target") == "update_conflict"]
    risk_rows = [row for row in hypothesis if row.get("target") == "client_risk"]
    comm = _read_csv(run_dir / "communication.csv")
    return {
        "method": method,
        "seed": last.get("seed", ""),
        "dataset": last.get("dataset", ""),
        "heterogeneity": last.get("heterogeneity", ""),
        "rounds": len(metrics),
        "overall_support": support,
        "last_mean_eval_acc": _float(last.get("mean_eval_acc", "")),
        "last_worst_client_acc": _float(last.get("worst_client_acc", "")),
        "last_worst_client_risk": _float(last.get("worst_client_risk", "")),
        "mean_update_conflict": _mean_metric(diagnostics, "mean_update_conflict"),
        "mean_geo_update_conflict_corr": _mean_metric(diagnostics, "geo_update_conflict_corr"),
        "mean_geo_client_risk_corr": _mean_metric(diagnostics, "geo_client_risk_corr"),
        "mean_coverage_client_risk_corr": _mean_metric(diagnostics, "coverage_client_risk_corr"),
        "mean_geo_label_support_risk_corr": _mean_metric(diagnostics, "geo_label_support_risk_corr"),
        "mean_coverage_label_support_risk_corr": _mean_metric(diagnostics, "coverage_label_support_risk_corr"),
        "mean_risk_geo_score_client_risk_corr": _mean_metric(diagnostics, "risk_geo_score_client_risk_corr"),
        "mean_geo_risk_partial_label_complexity_corr": _mean_metric(
            diagnostics,
            "geo_risk_partial_label_complexity_corr",
        ),
        "mean_coverage_risk_partial_label_complexity_corr": _mean_metric(
            diagnostics,
            "coverage_risk_partial_label_complexity_corr",
        ),
        "support_update_conflict": update_rows[0].get("support_level", "") if update_rows else "",
        "support_client_risk": risk_rows[0].get("support_level", "") if risk_rows else "",
        "support_coverage_risk": coverage_rows[0].get("support_level", "") if coverage_rows else "",
        "support_label_support_risk": label_support_rows[0].get("support_level", "") if label_support_rows else "",
        "support_coverage_label_support_risk": coverage_label_support_rows[0].get("support_level", "")
        if coverage_label_support_rows
        else "",
        "mean_comm_fraction": _mean_comm_fraction(comm),
        "mean_active_fraction": _mean_metric(comm, "active_fraction"),
        "mean_active_coverage_fraction": _mean_metric(comm, "active_coverage_fraction"),
        "mean_sent_to_active_ratio": _mean_metric(comm, "sent_to_active_ratio"),
        "run_dir": str(run_dir),
    }


def _write_comparison(run_root: Path, rows: list[dict[str, str | float]]) -> None:
    path = run_root / "method_comparison.csv"
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(run_root: Path, rows: list[dict[str, str | float]]) -> None:
    best_risk = min(rows, key=lambda row: float(row["last_worst_client_risk"]))
    best_conflict = min(rows, key=lambda row: float(row["mean_update_conflict"]))
    strongest_geo = max(rows, key=lambda row: float(row["mean_geo_update_conflict_corr"]))
    lines = [
        "# FedGeo Method Comparison",
        "",
        f"- Methods compared: `{len(rows)}`",
        f"- Best worst-client risk: `{best_risk['method']}` ({float(best_risk['last_worst_client_risk']):.4f})",
        f"- Lowest mean update conflict: `{best_conflict['method']}` ({float(best_conflict['mean_update_conflict']):.4f})",
        f"- Strongest geometry-conflict evidence: `{strongest_geo['method']}` ({float(strongest_geo['mean_geo_update_conflict_corr']):.4f})",
        "",
        "## Does This Support The Idea?",
        "",
        _idea_statement(rows),
        "",
        "## Method Rows",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"### {row['method']}",
                "",
                f"- Overall support: `{row['overall_support']}`",
                f"- Last mean eval acc: `{float(row['last_mean_eval_acc']):.4f}`",
                f"- Last worst-client risk: `{float(row['last_worst_client_risk']):.4f}`",
                f"- Mean update conflict: `{float(row['mean_update_conflict']):.4f}`",
                f"- Mean d_geo/conflict corr: `{float(row['mean_geo_update_conflict_corr']):.4f}`",
                f"- Mean d_geo/risk corr: `{float(row['mean_geo_client_risk_corr']):.4f}`",
                f"- Mean coverage/risk corr: `{float(row['mean_coverage_client_risk_corr']):.4f}`",
                f"- Mean d_geo/label-support risk corr: `{float(row['mean_geo_label_support_risk_corr']):.4f}`",
                f"- Mean coverage/label-support risk corr: `{float(row['mean_coverage_label_support_risk_corr']):.4f}`",
                f"- Mean risk-geo score/risk corr: `{float(row['mean_risk_geo_score_client_risk_corr']):.4f}`",
                f"- Mean d_geo/risk partial label-complexity corr: `{float(row['mean_geo_risk_partial_label_complexity_corr']):.4f}`",
                f"- Mean coverage/risk partial label-complexity corr: `{float(row['mean_coverage_risk_partial_label_complexity_corr']):.4f}`",
                f"- Mean communication fraction: `{float(row['mean_comm_fraction']):.4f}`",
                f"- Mean active update fraction: `{float(row['mean_active_fraction']):.4f}`",
                f"- Mean active coverage fraction: `{float(row['mean_active_coverage_fraction']):.4f}`",
                f"- Mean sent/active ratio: `{float(row['mean_sent_to_active_ratio']):.4f}`",
                "",
            ]
        )
    (run_root / "method_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


def _idea_statement(rows: list[dict[str, str | float]]) -> str:
    supportive = sum(str(row["overall_support"]) in {"preliminary_support", "partial_support"} for row in rows)
    mean_geo_conflict = float(np.mean([float(row["mean_geo_update_conflict_corr"]) for row in rows]))
    mean_geo_risk = float(np.mean([float(row["mean_geo_client_risk_corr"]) for row in rows]))
    mean_coverage_risk = float(np.mean([float(row["mean_coverage_client_risk_corr"]) for row in rows]))
    mean_risk_geo_risk = float(np.mean([float(row["mean_risk_geo_score_client_risk_corr"]) for row in rows]))
    mean_effective_risk = max(mean_geo_risk, mean_coverage_risk, mean_risk_geo_risk)
    if supportive >= max(1, len(rows) // 2) and (mean_geo_conflict > 0.2 or mean_effective_risk > 0.3):
        return (
            "The comparison is directionally supportive: geometry-conflict correlations are positive "
            f"on average ({mean_geo_conflict:.3f}), the strongest geometry-risk signal is positive "
            f"({mean_effective_risk:.3f}), and {supportive}/{len(rows)} methods report support. "
            "Treat this as a short-run diagnostic, not final evidence."
        )
    return (
        "The comparison is not yet strongly supportive. Inspect per-method rows and run more seeds or full-data rounds."
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _mean_metric(rows: list[dict[str, str]], key: str) -> float:
    values = [_float(row.get(key, "")) for row in rows]
    values = [value for value in values if np.isfinite(value)]
    return float(np.mean(values)) if values else 0.0


def _mean_comm_fraction(rows: list[dict[str, str]]) -> float:
    values = []
    for row in rows:
        sent = _float(row.get("sent_coordinates", ""))
        total = _float(row.get("total_coordinates", ""))
        if total > 0:
            values.append(sent / total)
    return float(np.mean(values)) if values else 1.0


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
