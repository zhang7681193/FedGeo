"""Hypothesis support reporting for FedGeo experiments."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


SIGNALS = [
    {
        "target": "update_conflict",
        "metric": "geo_update_conflict_corr",
        "question": "Does visual geometry predict update conflict?",
    },
    {
        "target": "client_risk",
        "metric": "geo_client_risk_corr",
        "question": "Does visual geometry predict client risk?",
    },
    {
        "target": "minority_or_coverage_risk",
        "metric": "coverage_client_risk_corr",
        "question": "Does coverage deficit track minority-domain or worst-client risk?",
    },
    {
        "target": "label_support_risk",
        "metric": "geo_label_support_risk_corr",
        "question": "Does visual geometry predict risk of the label support carried by a client?",
    },
    {
        "target": "coverage_label_support_risk",
        "metric": "coverage_label_support_risk_corr",
        "question": "Does coverage deficit track risk of under-covered client label support?",
    },
    {
        "target": "risk_geo_score",
        "metric": "risk_geo_score_client_risk_corr",
        "question": "Does the risk-oriented visual geometry score predict client risk?",
    },
]


def generate_hypothesis_report(run_dir: str | Path) -> dict[str, str | float]:
    """Create `hypothesis_summary.csv` and `hypothesis_report.md`.

    The report is intentionally conservative: it labels evidence as preliminary
    unless there are multiple rounds and consistently positive correlations.
    """
    run_dir = Path(run_dir)
    diagnostics_path = run_dir / "diagnostics.csv"
    if not diagnostics_path.exists():
        return {"overall_support": "unavailable", "reason": "diagnostics.csv not found"}

    rows = _read_csv(diagnostics_path)
    if not rows:
        return {"overall_support": "unavailable", "reason": "diagnostics.csv is empty"}

    summaries = [_summarize_signal(rows, signal) for signal in SIGNALS]
    overall = _overall_support(summaries, len(rows))
    _write_summary_csv(run_dir / "hypothesis_summary.csv", summaries, overall)
    _write_report(run_dir / "hypothesis_report.md", rows, summaries, overall)
    return overall


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _summarize_signal(rows: list[dict[str, str]], signal: dict[str, str]) -> dict[str, str | float]:
    values = np.asarray([_float(row.get(signal["metric"], "")) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "target": signal["target"],
            "metric": signal["metric"],
            "question": signal["question"],
            "rounds": 0,
            "mean_corr": 0.0,
            "median_corr": 0.0,
            "min_corr": 0.0,
            "max_corr": 0.0,
            "positive_round_fraction": 0.0,
            "support_level": "unavailable",
            "interpretation": "No finite correlation values were logged.",
        }

    mean_corr = float(np.mean(values))
    positive_fraction = float(np.mean(values > 0.0))
    if values.size < 3:
        support_level = "insufficient_rounds"
    elif mean_corr >= 0.3 and positive_fraction >= 0.7:
        support_level = "supports"
    elif mean_corr >= 0.1 and positive_fraction >= 0.6:
        support_level = "weak_support"
    elif mean_corr <= -0.1:
        support_level = "contradicts"
    else:
        support_level = "mixed"

    return {
        "target": signal["target"],
        "metric": signal["metric"],
        "question": signal["question"],
        "rounds": int(values.size),
        "mean_corr": mean_corr,
        "median_corr": float(np.median(values)),
        "min_corr": float(np.min(values)),
        "max_corr": float(np.max(values)),
        "positive_round_fraction": positive_fraction,
        "support_level": support_level,
        "interpretation": _interpret_signal(signal["target"], support_level, mean_corr, positive_fraction),
    }


def _overall_support(summaries: list[dict[str, str | float]], rounds: int) -> dict[str, str | float]:
    levels = [str(summary["support_level"]) for summary in summaries]
    by_target = {str(summary["target"]): str(summary["support_level"]) for summary in summaries}
    supportive_levels = {"supports", "weak_support"}
    support_count = sum(level in supportive_levels for level in levels)
    risk_geo_supported = by_target.get("risk_geo_score") in supportive_levels
    conflict_supported = by_target.get("update_conflict") in supportive_levels
    raw_risk_targets = {
        "client_risk",
        "minority_or_coverage_risk",
        "label_support_risk",
        "coverage_label_support_risk",
    }
    contradict_count = sum(
        level == "contradicts"
        for summary, level in zip(summaries, levels)
        if not (risk_geo_supported and str(summary["target"]) in raw_risk_targets)
    )
    if rounds < 3:
        label = "insufficient_rounds"
        statement = "Too few rounds for a scientific claim; use this only as a pipeline check."
    elif contradict_count:
        label = "mixed_or_contradictory"
        statement = "At least one target contradicts the hypothesis; inspect per-signal evidence."
    elif conflict_supported and risk_geo_supported:
        label = "preliminary_support"
        statement = (
            "Preliminary evidence supports the FedGeo hypothesis: geometry tracks update conflict, "
            "and the risk-oriented geometry score tracks client risk."
        )
    elif risk_geo_supported:
        label = "partial_support"
        statement = (
            "Risk-oriented visual geometry tracks client risk, but conflict evidence is weaker in this run."
        )
    elif support_count >= 2 and levels[0] == "supports":
        label = "preliminary_support"
        statement = "Preliminary evidence supports the FedGeo hypothesis in this run."
    elif support_count >= 1:
        label = "partial_support"
        statement = "Evidence supports part of the FedGeo hypothesis, but not all targets."
    else:
        label = "no_clear_support"
        statement = "This run does not provide clear support for the FedGeo hypothesis."
    return {"overall_support": label, "statement": statement, "rounds": rounds}


def _write_summary_csv(path: Path, summaries: list[dict[str, str | float]], overall: dict[str, str | float]) -> None:
    fieldnames = [
        "overall_support",
        "target",
        "metric",
        "question",
        "rounds",
        "mean_corr",
        "median_corr",
        "min_corr",
        "max_corr",
        "positive_round_fraction",
        "support_level",
        "interpretation",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({"overall_support": overall["overall_support"], **summary})


def _write_report(
    path: Path,
    rows: list[dict[str, str]],
    summaries: list[dict[str, str | float]],
    overall: dict[str, str | float],
) -> None:
    first = rows[0]
    lines = [
        "# FedGeo Hypothesis Report",
        "",
        f"- Method: `{first.get('method', 'unknown')}`",
        f"- Seed: `{first.get('seed', 'unknown')}`",
        f"- Dataset: `{first.get('dataset', 'unknown')}`",
        f"- Heterogeneity: `{first.get('heterogeneity', 'unknown')}`",
        f"- Rounds: `{overall['rounds']}`",
        f"- Overall support: `{overall['overall_support']}`",
        "",
        str(overall["statement"]),
        "",
        "## Evidence",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"### {summary['target']}",
                "",
                f"- Question: {summary['question']}",
                f"- Metric: `{summary['metric']}`",
                f"- Mean correlation: `{float(summary['mean_corr']):.4f}`",
                f"- Median correlation: `{float(summary['median_corr']):.4f}`",
                f"- Positive round fraction: `{float(summary['positive_round_fraction']):.2f}`",
                f"- Support level: `{summary['support_level']}`",
                "",
                str(summary["interpretation"]),
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation Rule",
            "",
            "This report treats consistently positive correlations as preliminary support, not proof.",
            "A convincing scientific claim still needs multiple seeds, datasets, and comparisons against baselines.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _interpret_signal(target: str, support_level: str, mean_corr: float, positive_fraction: float) -> str:
    if support_level == "supports":
        return (
            f"{target} shows consistent positive evidence: mean correlation is {mean_corr:.3f} "
            f"and {positive_fraction:.0%} of rounds are positive."
        )
    if support_level == "weak_support":
        return (
            f"{target} is directionally aligned with the hypothesis, but the effect is modest "
            f"(mean correlation {mean_corr:.3f})."
        )
    if support_level == "contradicts":
        return f"{target} is negatively associated with the geometry signal in this run."
    if support_level == "insufficient_rounds":
        return f"{target} cannot be judged from fewer than three rounds."
    return f"{target} is mixed in this run; more seeds or datasets are needed."


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")
