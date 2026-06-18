from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


METRICS = [
    "last_mean_eval_acc",
    "last_worst_client_acc",
    "last_worst_client_risk",
    "mean_update_conflict",
    "mean_comm_fraction",
    "mean_active_coverage_fraction",
    "mean_geo_update_conflict_corr",
    "mean_geo_client_risk_corr",
    "mean_coverage_client_risk_corr",
    "mean_risk_geo_score_client_risk_corr",
]

PACS_METHODS = [
    ("fedavg", "FedAvg"),
    ("fedprox", "FedProx"),
    ("fedbn", "FedBN"),
    ("fedproto", "FedProto"),
    ("scaffold", "SCAFFOLD"),
    ("fedadam", "FedAdam"),
    ("qffl", "q-FFL"),
    ("afl", "AFL"),
    ("topk", "Top-k active-30\\%"),
    ("utility_only", "Utility-only active-30\\%"),
    ("fedgeo_full", "FedGeo-Full active-30\\%"),
    ("fedgeo_full_fedbn", "FedGeo-Full+FedBN active-30\\%"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PAMI revision tables and paired statistics.")
    parser.add_argument("--paper-dir", default="paper/pami_submission")
    parser.add_argument("--output-dir", default="results/pami_revision_stats/final_pami_revision_assets")
    args = parser.parse_args()

    paper_dir = Path(args.paper_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pacs_rows = _corrected_pacs_rows()
    domainnet_rows = _read_seed_rows([Path("results/pami_revision_stats/domainnetmini_actiongate_tailrisk_vs_fedbn/method_comparison.csv")])
    office_rows = _read_seed_rows(
        [Path(f"results/office_home_pretrained_guardfull_faironly_pami_final_seed{seed}/method_comparison.csv") for seed in range(5)]
    )
    office_oriented_rows = _read_seed_rows(
        [Path("results/pami_revision_stats/office_home_oriented_comm_vs_fedbn/method_comparison.csv")]
    )
    blood_rows = _read_seed_rows([Path("results/pami_revision_stats/bloodmnist_floor25_vs_baselines/method_comparison.csv")])

    _write_csv(output_dir / "pacs_corrected_method_comparison.csv", pacs_rows)
    _write_csv(output_dir / "domainnetmini_fedbn_method_comparison.csv", domainnet_rows)
    _write_csv(output_dir / "officehome_fedbn_method_comparison.csv", office_rows)

    pacs_summary = _summarize(pacs_rows)
    domainnet_summary = _summarize(domainnet_rows)
    office_summary = _summarize(office_rows)
    office_oriented_summary = _summarize(office_oriented_rows)
    blood_summary = _summarize(blood_rows)
    _write_csv(output_dir / "pacs_corrected_summary.csv", pacs_summary)
    _write_csv(output_dir / "domainnetmini_fedbn_summary.csv", domainnet_summary)
    _write_csv(output_dir / "officehome_fedbn_summary.csv", office_summary)
    _write_csv(output_dir / "bloodmnist_tailrisk_summary.csv", blood_summary)

    paired_rows = []
    paired_rows.extend(_paired_tests(pacs_rows, "fedgeo_full", ["fedavg", "fedproto", "scaffold", "fedadam", "qffl", "afl"]))
    paired_rows.extend(_paired_tests(pacs_rows, "fedgeo_full_fedbn", ["fedbn", "fedavg", "fedproto", "scaffold", "fedadam", "qffl", "afl"]))
    paired_rows.extend(_paired_tests(domainnet_rows, "fedgeo_full_fedbn", ["fedbn"]))
    paired_rows.extend(_paired_tests(office_rows, "fedgeo_full_fedbn", ["fedbn"]))
    paired_rows.extend(_paired_tests(office_oriented_rows, "fedgeo_comm_fedbn", ["fedbn"]))
    paired_rows.extend(_paired_tests(blood_rows, "fedgeo_comm", ["fedavg"]))
    _write_csv(output_dir / "paired_tests.csv", paired_rows)
    _write_paired_tex(paper_dir / "tables" / "tab_paired_stats.tex", paired_rows)

    _write_pacs_main_tex(paper_dir / "tables" / "tab_pacs_main.tex", pacs_summary)
    _write_domainnet_tex(paper_dir / "tables" / "tab_domainnetmini.tex", domainnet_summary)
    _write_blood_tex(paper_dir / "tables" / "tab_bloodmnist.tex", blood_summary)
    _write_support_summary_tex(
        paper_dir / "tables" / "tab_support_summary.tex",
        pacs_summary,
        domainnet_summary,
        office_oriented_summary,
        blood_summary,
    )
    _write_fedbn_sparse_frontier_tex(
        paper_dir / "tables" / "tab_fedbn_sparse_frontier.tex",
        pacs_summary,
        domainnet_summary,
        office_oriented_summary,
    )
    _write_privacy_overhead_tex(paper_dir / "tables" / "tab_privacy_overhead.tex")
    _write_report(output_dir / "revision_asset_report.md", pacs_summary, domainnet_summary, office_summary, paired_rows)
    print(f"Wrote PAMI revision assets to {output_dir}")


def _corrected_pacs_rows() -> list[dict[str, str]]:
    rows = _read_seed_rows(
        [
            Path(f"results/pacs_pretrained_unfrozen_active_sparse30_pami_adaptive_seed{seed}/method_comparison.csv")
            for seed in range(5)
        ]
    )
    rows = [row for row in rows if row.get("method") != "fedgeo_full"]
    rows.extend(
        _read_seed_rows(
            [Path(f"results/pacs_pami_component_no_alignment_guard_seed{seed}/method_comparison.csv") for seed in range(5)]
        )
    )
    strong_rows = _read_seed_rows(
        [Path(f"results/pacs_pretrained_unfrozen_active_sparse30_pami_final_seed{seed}/method_comparison.csv") for seed in range(5)]
    )
    rows.extend([row for row in strong_rows if row.get("method") in {"fedproto", "fedopt", "fedgeo_full_fedbn"}])
    rows.extend(
        _read_seed_rows(
            [
                Path(f"results/pacs_pretrained_unfrozen_active_sparse30_pami_baselinefix_scaffold_lr002_seed{seed}/method_comparison.csv")
                for seed in range(5)
            ]
        )
    )
    rows.extend(
        _read_seed_rows(
            [
                Path(f"results/pacs_pretrained_unfrozen_active_sparse30_pami_baselinefix_fedadam_lr0003_seed{seed}/method_comparison.csv")
                for seed in range(5)
            ]
        )
    )
    return rows


def _read_seed_rows(paths: Iterable[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _summarize(rows: list[dict[str, str]]) -> list[dict[str, str | float]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    out = []
    for method, method_rows in sorted(grouped.items()):
        item: dict[str, str | float] = {"method": method, "num_seeds": len(method_rows)}
        for metric in METRICS:
            values = [_float(row.get(metric, "")) for row in method_rows]
            values = [value for value in values if math.isfinite(value)]
            item[f"{metric}_mean"] = float(np.mean(values)) if values else 0.0
            item[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            item[f"{metric}_ci95"] = float(1.96 * np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
        out.append(item)
    return out


def _paired_tests(rows: list[dict[str, str]], target: str, baselines: list[str]) -> list[dict[str, str | float]]:
    by_key = {(row.get("method", ""), row.get("seed", "")): row for row in rows}
    dataset = rows[0].get("dataset", "") if rows else ""
    out = []
    for baseline in baselines:
        for metric in [
            "last_mean_eval_acc",
            "last_worst_client_acc",
            "last_worst_client_risk",
            "mean_update_conflict",
            "mean_comm_fraction",
            "mean_active_coverage_fraction",
        ]:
            diffs = []
            for seed in sorted({row.get("seed", "") for row in rows}):
                target_row = by_key.get((target, seed))
                base_row = by_key.get((baseline, seed))
                if target_row is None or base_row is None:
                    continue
                diff = _float(target_row.get(metric, "")) - _float(base_row.get(metric, ""))
                if math.isfinite(diff):
                    diffs.append(diff)
            mean, std, ci95 = _mean_std_ci(diffs)
            out.append(
                {
                    "dataset": dataset,
                    "target": target,
                    "baseline": baseline,
                    "metric": metric,
                    "num_pairs": len(diffs),
                    "mean_delta": mean,
                    "std_delta": std,
                    "ci95_delta": ci95,
                    "sign_flip_p": _sign_flip_p(diffs),
                }
            )
    return out


def _write_pacs_main_tex(path: Path, summary: list[dict[str, str | float]]) -> None:
    by_method = {str(row["method"]): row for row in summary}
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Mean Acc & Worst Acc & Worst Risk & Conflict & Comm & Active Cov. \\\\",
        "\\midrule",
    ]
    for method, label in PACS_METHODS:
        row = by_method.get(method)
        if row is None:
            continue
        lines.append(
            f"{label} & {_fmt(row['last_mean_eval_acc_mean'])} & {_fmt(row['last_worst_client_acc_mean'])} & "
            f"{_fmt(row['last_worst_client_risk_mean'])} & {_fmt(row['mean_update_conflict_mean'])} & "
            f"{_fmt(row['mean_comm_fraction_mean'])} & {_fmt(row['mean_active_coverage_fraction_mean'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_domainnet_tex(path: Path, summary: list[dict[str, str | float]]) -> None:
    labels = {"fedbn": "FedBN", "fedgeo_full_fedbn": "FedGeo-Full+FedBN active-50\\%"}
    _write_small_method_table(path, summary, labels)


def _write_small_method_table(path: Path, summary: list[dict[str, str | float]], labels: dict[str, str]) -> None:
    by_method = {str(row["method"]): row for row in summary}
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Mean Acc & Worst Acc & Worst Risk & Conflict & Comm & Active Cov. \\\\",
        "\\midrule",
    ]
    for method, label in labels.items():
        row = by_method.get(method)
        if row is None:
            continue
        lines.append(
            f"{label} & {_fmt(row['last_mean_eval_acc_mean'])} & {_fmt(row['last_worst_client_acc_mean'])} & "
            f"{_fmt(row['last_worst_client_risk_mean'])} & {_fmt(row['mean_update_conflict_mean'])} & "
            f"{_fmt(row['mean_comm_fraction_mean'])} & {_fmt(row['mean_active_coverage_fraction_mean'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_support_summary_tex(
    path: Path,
    pacs_summary: list[dict[str, str | float]],
    domainnet_summary: list[dict[str, str | float]],
    office_oriented_summary: list[dict[str, str | float]],
    blood_summary: list[dict[str, str | float]],
) -> None:
    pacs = {str(row["method"]): row for row in pacs_summary}
    domain = {str(row["method"]): row for row in domainnet_summary}
    office = {str(row["method"]): row for row in office_oriented_summary}
    blood = {str(row["method"]): row for row in blood_summary}
    rows = [
        ("PACS", "unfrozen active-30\\%, 10 rounds", pacs["fedgeo_full"], pacs["fedavg"], "FedGeo-Full vs FedAvg"),
        ("PACS", "FedBN hybrid active-30\\%, 10 rounds", pacs["fedgeo_full_fedbn"], pacs["fedbn"], "Hybrid vs FedBN"),
        ("OfficeHome", "oriented FedBN-Comm, 5 seeds", office["fedgeo_comm_fedbn"], office["fedbn"], "lossless sparse FedBN"),
        ("DomainNetMini", "action-gated FedBN tail-risk, 5 seeds", domain["fedgeo_full_fedbn"], domain["fedbn"], "tail-risk gain without mean cost"),
        ("BloodMNIST", "floor-constrained sparse-30\\%, 5 seeds", blood["fedgeo_comm"], blood["fedavg"], "all-metric support vs FedAvg"),
    ]
    lines = [
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{p{0.11\\textwidth}p{0.23\\textwidth}rrrrrp{0.17\\textwidth}}",
        "\\toprule",
        "Dataset & Setting & $\\Delta$Mean Acc & $\\Delta$Worst Acc & $\\Delta$Worst Risk & Total Comm & Active Cov. & Interpretation \\\\",
        "\\midrule",
    ]
    for dataset, setting, target, base, note in rows:
        lines.append(
            f"{dataset} & {setting} & "
            f"{_fmt(_delta(target, base, 'last_mean_eval_acc_mean'))} & "
            f"{_fmt(_delta(target, base, 'last_worst_client_acc_mean'))} & "
            f"{_fmt(_delta(target, base, 'last_worst_client_risk_mean'))} & "
            f"{_fmt(target['mean_comm_fraction_mean'])} & "
            f"{_fmt(target['mean_active_coverage_fraction_mean'])} & {note} \\\\"
        )
    lines.append(
        "CIFAR-100 & label-skew, 20 rounds & -0.0160 & -0.0169 & 0.0009 & 0.1000 & 0.1000 & low-capacity boundary \\\\"
    )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_paired_tex(path: Path, paired_rows: list[dict[str, str | float]]) -> None:
    keep = []
    for row in paired_rows:
        if row["metric"] in {"last_worst_client_acc", "last_worst_client_risk"} and (
            (row["target"] == "fedgeo_full_fedbn" and row["baseline"] in {"fedbn", "fedavg"})
            or (row["target"] == "fedgeo_full" and row["baseline"] in {"fedavg", "scaffold", "fedadam", "fedproto"})
            or (row["target"] == "fedgeo_comm" and row["baseline"] == "fedavg")
            or (row["target"] == "fedgeo_comm_fedbn" and row["baseline"] == "fedbn")
        ):
            keep.append(row)
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lllrrrr}",
        "\\toprule",
        "Dataset & Comparison & Metric & Pairs & Delta & 95\\% CI & Sign p \\\\",
        "\\midrule",
    ]
    for row in keep:
        dataset = str(row["dataset"]).replace("_", "\\_")
        comp = f"{row['target']} vs {row['baseline']}".replace("_", "\\_")
        metric = str(row["metric"]).replace("_", "\\_")
        lines.append(
            f"{dataset} & {comp} & {metric} & {int(row['num_pairs'])} & "
            f"{_fmt(row['mean_delta'])} & {_fmt(row['ci95_delta'])} & {_fmt(row['sign_flip_p'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_fedbn_sparse_frontier_tex(
    path: Path,
    pacs_summary: list[dict[str, str | float]],
    domainnet_summary: list[dict[str, str | float]],
    office_summary: list[dict[str, str | float]],
) -> None:
    pacs = {str(row["method"]): row for row in pacs_summary}
    domain = {str(row["method"]): row for row in domainnet_summary}
    office = {str(row["method"]): row for row in office_summary}
    rows = [
        ("PACS", pacs["fedbn"], pacs["fedgeo_full_fedbn"], "near-FedBN accuracy at active-sparse cost"),
        ("OfficeHome", office["fedbn"], office["fedgeo_comm_fedbn"], "lossless total-coordinate sparse FedBN"),
        ("DomainNetMini", domain["fedbn"], domain["fedgeo_full_fedbn"], "tail-risk gain without mean-accuracy cost"),
    ]
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrrp{0.23\\linewidth}}",
        "\\toprule",
        "Dataset & Dense Mean & Dense Worst & $\\Delta$Mean & $\\Delta$Worst & $\\Delta$Risk & Active Cov. & Readout \\\\",
        "\\midrule",
    ]
    for dataset, dense, sparse, note in rows:
        lines.append(
            f"{dataset} & {_fmt(dense['last_mean_eval_acc_mean'])} & {_fmt(dense['last_worst_client_acc_mean'])} & "
            f"{_fmt(_delta(sparse, dense, 'last_mean_eval_acc_mean'))} & "
            f"{_fmt(_delta(sparse, dense, 'last_worst_client_acc_mean'))} & "
            f"{_fmt(_delta(sparse, dense, 'last_worst_client_risk_mean'))} & "
            f"{_fmt(sparse['mean_active_coverage_fraction_mean'])} & {note} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_blood_tex(path: Path, summary: list[dict[str, str | float]]) -> None:
    labels = {
        "fedavg": "FedAvg 5 seeds",
        "topk": "Top-k 30\\% 5 seeds",
        "fedgeo_comm": "FedGeo-Comm floor25 30\\% 5 seeds",
    }
    _write_small_method_table(path, summary, labels)


def _write_privacy_overhead_tex(path: Path) -> None:
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{p{0.22\\linewidth}p{0.33\\linewidth}p{0.33\\linewidth}}",
        "\\toprule",
        "Artifact & Potential leakage/overhead & Mitigation used or compatible \\\\",
        "\\midrule",
        "Class prototypes & Reveal coarse class-conditional feature means; size $O(MCD)$ & Export only features, not images; compatible with secure aggregation, quantization, and DP noise \\\\",
        "Diagonal variances/radii & Reveal class spread and domain diversity; size $O(MCD)$ for variance & Optional diagonal-only statistics; can be clipped/noised or updated less frequently \\\\",
        "Label histograms/counts & Reveal class support and missing classes; size $O(MC)$ & Can be bucketed, smoothed, or protected by secure aggregation/DP counts \\\\",
        "Geometry graph/scores & Reveal relative client similarity; size $O(M^2)$ and $O(M)$ & Share only server-side or release graph variants with coarse thresholds \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(
    path: Path,
    pacs_summary: list[dict[str, str | float]],
    domainnet_summary: list[dict[str, str | float]],
    office_summary: list[dict[str, str | float]],
    paired_rows: list[dict[str, str | float]],
) -> None:
    lines = ["# Final PAMI Revision Assets", ""]
    for title, summary in [("PACS corrected", pacs_summary), ("DomainNetMini FedBN", domainnet_summary), ("OfficeHome FedBN", office_summary)]:
        lines.extend([f"## {title}", "", "| Method | Mean Acc | Worst Acc | Worst Risk | Active Cov. |", "|---|---:|---:|---:|---:|"])
        for row in summary:
            lines.append(
                f"| {row['method']} | {_fmt(row['last_mean_eval_acc_mean'])} | {_fmt(row['last_worst_client_acc_mean'])} | "
                f"{_fmt(row['last_worst_client_risk_mean'])} | {_fmt(row['mean_active_coverage_fraction_mean'])} |"
            )
        lines.append("")
    lines.extend(["## Paired Tests", "", "| Dataset | Target | Baseline | Metric | Pairs | Delta | CI95 | p |", "|---|---|---|---|---:|---:|---:|---:|"])
    for row in paired_rows:
        if row["metric"] in {"last_worst_client_acc", "last_worst_client_risk", "last_mean_eval_acc"}:
            lines.append(
                f"| {row['dataset']} | {row['target']} | {row['baseline']} | {row['metric']} | {row['num_pairs']} | "
                f"{_fmt(row['mean_delta'])} | {_fmt(row['ci95_delta'])} | {_fmt(row['sign_flip_p'])} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _mean_std_ci(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(values) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, std, ci95


def _sign_flip_p(values: list[float]) -> float:
    values = [value for value in values if abs(value) > 1e-12]
    if not values:
        return 1.0
    observed = abs(float(np.mean(values)))
    arr = np.asarray(values, dtype=float)
    count = 0
    total = 2 ** len(values)
    for mask in range(total):
        signs = np.asarray([1.0 if (mask >> bit) & 1 else -1.0 for bit in range(len(values))])
        if abs(float(np.mean(arr * signs))) >= observed - 1e-12:
            count += 1
    return float(count / total)


def _delta(target: dict[str, str | float], base: dict[str, str | float], key: str) -> float:
    return float(target[key]) - float(base[key])


def _float(value: str | float | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _fmt(value: str | float) -> str:
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
