"""Build the PACS 10-seed core FedAvg vs FedGeo-Full stability table."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

METRICS = [
    ("last_mean_eval_acc", "Mean Acc", "pos"),
    ("last_worst_client_acc", "Worst Acc", "pos"),
    ("last_worst_client_risk", "Worst Risk", "neg"),
    ("mean_update_conflict", "Conflict", "neg"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-prefix", default="results/pacs_pretrained_unfrozen_active_sparse30_pami_adaptive_seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--out-tex", default="paper/pami_submission/tables/tab_pacs_core_10seed.tex")
    parser.add_argument("--out-csv", default="results/pami_revision_stats/pacs_pami_adaptive_core_10seed/core_10seed_paired_deltas.csv")
    args = parser.parse_args()

    rows = []
    for seed in args.seeds:
        path = Path(f"{args.run_prefix}{seed}") / "method_comparison.csv"
        methods = {row["method"]: row for row in _read_csv(path)}
        if "fedavg" not in methods or "fedgeo_full" not in methods:
            raise SystemExit(f"Missing fedavg/fedgeo_full in {path}")
        out = {"seed": seed}
        for key, _, _ in METRICS:
            fedavg = _float(methods["fedavg"][key])
            fedgeo = _float(methods["fedgeo_full"][key])
            out[f"fedavg_{key}"] = fedavg
            out[f"fedgeo_full_{key}"] = fedgeo
            out[f"delta_{key}"] = fedgeo - fedavg
        for key in ("mean_comm_fraction", "mean_active_coverage_fraction"):
            out[f"fedavg_{key}"] = _float(methods["fedavg"][key])
            out[f"fedgeo_full_{key}"] = _float(methods["fedgeo_full"][key])
        rows.append(out)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    _write_csv(Path(args.out_csv), rows)
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text(_render_table(rows), encoding="utf-8")
    print(f"Wrote {args.out_tex}")
    print(f"Wrote {args.out_csv}")


def _render_table(rows: list[dict[str, float]]) -> str:
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Mean Acc & Worst Acc & Worst Risk & Conflict & Comm & Active Cov. \\\\",
        "\\midrule",
    ]
    for method, label in [("fedavg", "FedAvg"), ("fedgeo_full", "FedGeo-Full active-30\\%")]:
        values = [
            _mean([row[f"{method}_last_mean_eval_acc"] for row in rows]),
            _mean([row[f"{method}_last_worst_client_acc"] for row in rows]),
            _mean([row[f"{method}_last_worst_client_risk"] for row in rows]),
            _mean([row[f"{method}_mean_update_conflict"] for row in rows]),
            _mean([row[f"{method}_mean_comm_fraction"] for row in rows]),
            _mean([row[f"{method}_mean_active_coverage_fraction"] for row in rows]),
        ]
        lines.append(label + " & " + " & ".join(_fmt(value) for value in values) + " \\\\")
    lines.append("\\midrule")
    deltas = []
    wins = []
    for key, _, direction in METRICS:
        vals = [row[f"delta_{key}"] for row in rows]
        deltas.append(_mean(vals))
        wins.append(_wins(vals, direction))
    lines.append(
        "FedGeo-Full minus FedAvg & "
        + " & ".join(_fmt(value) for value in deltas)
        + " & -- & -- \\\\"
    )
    lines.append(
        "Improving seeds & "
        + " & ".join(f"{win}/{len(rows)}" for win in wins)
        + " & -- & -- \\\\"
    )
    pvals = []
    for (key, _, direction), win in zip(METRICS, wins):
        pvals.append(_sign_p(win, len(rows)))
    lines.append(
        "One-sided sign-test $p$ & "
        + " & ".join(_fmt_p(value) for value in pvals)
        + " & -- & -- \\\\"
    )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _wins(values: list[float], direction: str) -> int:
    if direction == "pos":
        return sum(value > 0 for value in values)
    return sum(value < 0 for value in values)


def _sign_p(wins: int, total: int) -> float:
    return sum(math.comb(total, i) for i in range(wins, total + 1)) / (2**total)


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _fmt_p(value: float) -> str:
    return f"{value:.4f}"


if __name__ == "__main__":
    main()
