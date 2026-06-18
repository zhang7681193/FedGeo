"""Assess whether FedGeo evidence is ready for downstream projects."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess FedAdapterManifold/FedRisk readiness.")
    parser.add_argument("--micro-summary", type=str, required=True)
    parser.add_argument("--full-summary", type=str, default=None)
    parser.add_argument("--output", type=str, default="results/downstream_handoff")
    args = parser.parse_args()

    micro_rows = _read_csv(Path(args.micro_summary) / "multiseed_method_summary.csv")
    full_rows = _read_csv(Path(args.full_summary) / "multiseed_method_summary.csv") if args.full_summary else []
    assessment = _assess(micro_rows, full_rows)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "downstream_readiness.csv", assessment)
    _write_report(output_dir / "downstream_handoff_report.md", assessment, args.micro_summary, args.full_summary)
    print(f"Wrote downstream handoff report to {output_dir}")


def _assess(micro_rows: list[dict[str, str]], full_rows: list[dict[str, str]]) -> list[dict[str, str | float]]:
    micro_geo_conflict = _mean(micro_rows, "mean_geo_update_conflict_corr_mean")
    micro_geo_risk = _mean(micro_rows, "mean_geo_client_risk_corr_mean")
    micro_coverage_risk = _mean(micro_rows, "mean_coverage_client_risk_corr_mean")
    micro_support_fraction = _mean(micro_rows, "support_fraction")

    full_geo_conflict = _mean(full_rows, "mean_geo_update_conflict_corr_mean") if full_rows else 0.0
    full_geo_risk = _mean(full_rows, "mean_geo_client_risk_corr_mean") if full_rows else 0.0
    full_coverage_risk = _mean(full_rows, "mean_coverage_client_risk_corr_mean") if full_rows else 0.0

    adapter_ready = micro_geo_conflict >= 0.3 and micro_support_fraction >= 0.7
    if full_rows:
        adapter_ready = adapter_ready and full_geo_conflict >= 0.3

    risk_ready = micro_geo_risk > 0.0 and micro_coverage_risk > 0.0
    if full_rows:
        risk_ready = risk_ready and full_geo_risk > 0.0 and full_coverage_risk > 0.0

    return [
        {
            "project": "FedAdapterManifold",
            "ready": str(bool(adapter_ready)),
            "readiness_level": "start_now" if adapter_ready else "wait",
            "main_signal": "d_geo predicts update conflict",
            "micro_geo_conflict_corr": micro_geo_conflict,
            "full_geo_conflict_corr": full_geo_conflict,
            "micro_support_fraction": micro_support_fraction,
            "recommendation": (
                "Start manifold/adaptation design using geometry_graph and prototypes."
                if adapter_ready
                else "Collect stronger geometry-conflict evidence before starting."
            ),
        },
        {
            "project": "FedRisk",
            "ready": str(bool(risk_ready)),
            "readiness_level": "start_interface_and_diagnostics" if risk_ready else "wait",
            "main_signal": "d_geo and coverage deficit are positively associated with client risk",
            "micro_geo_risk_corr": micro_geo_risk,
            "micro_coverage_risk_corr": micro_coverage_risk,
            "full_geo_risk_corr": full_geo_risk,
            "full_coverage_risk_corr": full_coverage_risk,
            "recommendation": (
                "Start risk feature interface and risk scoring; keep collecting stronger full-data evidence."
                if risk_ready
                else "Improve or collect risk evidence before risk scoring."
            ),
        },
    ]


def _write_report(
    path: Path,
    assessment: list[dict[str, str | float]],
    micro_summary: str,
    full_summary: str | None,
) -> None:
    lines = [
        "# Downstream Handoff Report",
        "",
        f"- Micro summary: `{micro_summary}`",
        f"- Full summary: `{full_summary or 'not provided'}`",
        "",
    ]
    for row in assessment:
        lines.extend(
            [
                f"## {row['project']}",
                "",
                f"- Ready: `{row['ready']}`",
                f"- Readiness level: `{row['readiness_level']}`",
                f"- Main signal: {row['main_signal']}",
                f"- Recommendation: {row['recommendation']}",
                "",
            ]
        )
        metric_keys = [key for key in row.keys() if key.endswith("_corr") or key.endswith("_fraction")]
        for key in metric_keys:
            lines.append(f"- {key}: `{float(row[key]):.4f}`")
        lines.append("")
    lines.extend(
        [
            "## How To Use The Two Downstream Inputs",
            "",
            "FedAdapterManifold should load `geometry_graph_round_{t}.npy`, `d_geo_round_{t}.npy`, and `prototypes_round_{t}.pkl`.",
            "FedRisk should load `d_geo`, novelty scores, coverage deficit scores, and then join them with `per_client_metrics.csv` risk labels.",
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
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows: list[dict[str, str]], key: str) -> float:
    values = []
    for row in rows:
        try:
            values.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return float(np.mean(values)) if values else 0.0


if __name__ == "__main__":
    main()
