"""Build the OfficeCaltech 10-seed oriented communication table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


METHOD_LABELS = {
    "fedavg": "FedAvg",
    "topk": "Top-k active-30\\%",
    "fedgeo_comm": "Oriented FedGeo-Comm active-30\\%",
}

METRICS = [
    "last_mean_eval_acc",
    "last_worst_client_acc",
    "last_worst_client_risk",
    "mean_update_conflict",
    "mean_comm_fraction",
    "mean_active_coverage_fraction",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-prefix", default="results/office_caltech_oriented_pareto_pilot_seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--out-tex", default="paper/pami_submission/tables/tab_office_caltech_oriented_comm.tex")
    parser.add_argument(
        "--out-deltas",
        default="results/pami_revision_stats/office_caltech_oriented_pareto_10seed/oriented_comm_10seed_deltas.csv",
    )
    parser.add_argument(
        "--out-per-seed-tex",
        default="paper/pami_submission/tables/tab_office_caltech_oriented_10seed_per_seed.tex",
    )
    parser.add_argument(
        "--out-manifest",
        default="results/pami_revision_stats/office_caltech_oriented_pareto_10seed/oriented_comm_10seed_audit_manifest.csv",
    )
    args = parser.parse_args()

    by_method = {method: [] for method in METHOD_LABELS}
    deltas = []
    for seed in args.seeds:
        path = Path(f"{args.run_prefix}{seed}") / "method_comparison.csv"
        rows = {row["method"]: row for row in _read_csv(path)}
        for method in METHOD_LABELS:
            by_method[method].append(rows[method])
        for baseline in ("fedavg", "topk"):
            out = {"seed": seed, "baseline": baseline}
            for metric in METRICS[:4]:
                out[f"delta_{metric}"] = _float(rows["fedgeo_comm"][metric]) - _float(rows[baseline][metric])
            deltas.append(out)

    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text(_render_table(by_method), encoding="utf-8")
    _write_csv(Path(args.out_deltas), deltas)
    Path(args.out_per_seed_tex).write_text(_render_per_seed(deltas), encoding="utf-8")
    _write_csv(Path(args.out_manifest), _build_manifest(args.seeds))
    print(f"Wrote {args.out_tex}")
    print(f"Wrote {args.out_deltas}")
    print(f"Wrote {args.out_per_seed_tex}")
    print(f"Wrote {args.out_manifest}")


def _render_table(by_method: dict[str, list[dict[str, str]]]) -> str:
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Mean Acc & Worst Acc & Worst Risk & Conflict & Comm & Active Cov. \\\\",
        "\\midrule",
    ]
    for method, label in METHOD_LABELS.items():
        vals = [_mean([_float(row[metric]) for row in by_method[method]]) for metric in METRICS]
        lines.append(label + " & " + " & ".join(_fmt(v) for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _render_per_seed(rows: list[dict[str, float | int | str]]) -> str:
    fedavg_rows = [row for row in rows if row["baseline"] == "fedavg"]
    topk_rows = [row for row in rows if row["baseline"] == "topk"]
    topk_by_seed = {row["seed"]: row for row in topk_rows}
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        "Seed & $\\Delta$Mean/FedAvg & $\\Delta$Worst/FedAvg & $\\Delta$Risk/FedAvg & $\\Delta$Conf./FedAvg & $\\Delta$Mean/Top-$k$ & $\\Delta$Worst/Top-$k$ & $\\Delta$Risk/Top-$k$ \\\\",
        "\\midrule",
    ]
    for row in fedavg_rows:
        topk = topk_by_seed[row["seed"]]
        lines.append(
            f"{row['seed']} & "
            f"{_fmt(row['delta_last_mean_eval_acc'])} & "
            f"{_fmt(row['delta_last_worst_client_acc'])} & "
            f"{_fmt(row['delta_last_worst_client_risk'])} & "
            f"{_fmt(row['delta_mean_update_conflict'])} & "
            f"{_fmt(topk['delta_last_mean_eval_acc'])} & "
            f"{_fmt(topk['delta_last_worst_client_acc'])} & "
            f"{_fmt(topk['delta_last_worst_client_risk'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _build_manifest(seeds: list[int]) -> list[dict[str, str | int]]:
    rows = []
    for seed in seeds:
        for method in ("fedavg", "topk", "fedgeo_comm"):
            root = Path(f"results/office_caltech_oriented_pareto_pilot_seed{seed}") / method
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "metrics": str(root / "metrics.csv"),
                    "per_client_metrics": str(root / "per_client_metrics.csv"),
                    "diagnostics": str(root / "diagnostics.csv"),
                    "communication": str(root / "communication.csv"),
                    "geometry_outputs": str(root / "geometry_outputs"),
                }
            )
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _float(value: str) -> float:
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _fmt(value: float) -> str:
    return f"{value:.4f}"


if __name__ == "__main__":
    main()
