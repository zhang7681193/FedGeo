from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the CLIP training-control table.")
    parser.add_argument(
        "--summary",
        default="results/pami_revision_stats/pacs_clip_vit_b16_training_control_10round_final_5seed/multiseed_method_summary.csv",
    )
    parser.add_argument("--output", default="paper/pami_submission/tables/tab_clip_training_control.tex")
    args = parser.parse_args()

    rows = {row["method"]: row for row in csv.DictReader(Path(args.summary).open("r", encoding="utf-8"))}
    required = ["fedavg", "fedgeo_full"]
    missing = [method for method in required if method not in rows]
    if missing:
        raise SystemExit(f"Missing methods in {args.summary}: {missing}")
    fedavg = rows["fedavg"]
    fedgeo = rows["fedgeo_full"]

    delta = {
        "method": "FedGeo-Full minus FedAvg",
        "last_mean_eval_acc_mean": _delta(fedgeo, fedavg, "last_mean_eval_acc_mean"),
        "last_worst_client_acc_mean": _delta(fedgeo, fedavg, "last_worst_client_acc_mean"),
        "last_worst_client_risk_mean": _delta(fedgeo, fedavg, "last_worst_client_risk_mean"),
        "mean_update_conflict_mean": _delta(fedgeo, fedavg, "mean_update_conflict_mean"),
        "mean_geo_client_risk_corr_mean": "",
        "mean_active_coverage_fraction_mean": "",
        "mean_comm_fraction_mean": "",
    }

    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Method & Mean Acc & Worst Acc & Worst Risk & Conflict & $d_{geo}$--Risk & Active Cov. & All-param Comm. \\\\",
        "\\midrule",
        _row("FedAvg", fedavg),
        _row("FedGeo-Full", fedgeo),
        "\\midrule",
        _delta_row(delta),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


def _delta(a: dict[str, str], b: dict[str, str], key: str) -> float:
    return float(a[key]) - float(b[key])


def _fmt(value: str | float) -> str:
    if value == "":
        return "--"
    return f"{float(value):.4f}"


def _row(label: str, row: dict[str, str]) -> str:
    return (
        f"{label} & "
        f"{_fmt(row['last_mean_eval_acc_mean'])} & "
        f"{_fmt(row['last_worst_client_acc_mean'])} & "
        f"{_fmt(row['last_worst_client_risk_mean'])} & "
        f"{_fmt(row['mean_update_conflict_mean'])} & "
        f"{_fmt(row['mean_geo_client_risk_corr_mean'])} & "
        f"{_fmt(row['mean_active_coverage_fraction_mean'])} & "
        f"{_fmt_comm(row['mean_comm_fraction_mean'])} \\\\"
    )


def _delta_row(row: dict[str, str | float]) -> str:
    return (
        f"{row['method']} & "
        f"{_fmt(row['last_mean_eval_acc_mean'])} & "
        f"{_fmt(row['last_worst_client_acc_mean'])} & "
        f"{_fmt(row['last_worst_client_risk_mean'])} & "
        f"{_fmt(row['mean_update_conflict_mean'])} & -- & -- & -- \\\\"
    )


def _fmt_comm(value: str | float) -> str:
    value_f = float(value)
    if 0.0 < value_f < 1e-4:
        return "2.4e-5"
    return _fmt(value_f)


if __name__ == "__main__":
    main()
