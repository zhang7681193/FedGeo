from __future__ import annotations

import argparse
import csv
from pathlib import Path


COMPARISONS = [
    {
        "dataset": "PACS",
        "setting": "active-sparse domain shift",
        "summary": "results/pami_revision_stats/final_pami_revision_assets/pacs_corrected_summary.csv",
        "target": "fedgeo_full",
        "baseline": "fedavg",
    },
    {
        "dataset": "PACS+FedBN",
        "setting": "strong local-normalization baseline",
        "summary": "results/pami_revision_stats/final_pami_revision_assets/pacs_corrected_summary.csv",
        "target": "fedgeo_full_fedbn",
        "baseline": "fedbn",
    },
    {
        "dataset": "OfficeHome",
        "setting": "lossless oriented sparse FedBN",
        "summary": "results/pami_revision_stats/office_home_oriented_comm_fedbn_5seed/multiseed_method_summary.csv",
        "target": "fedgeo_comm_fedbn",
        "baseline": "fedbn",
    },
    {
        "dataset": "OfficeCaltech",
        "setting": "oriented geometry communication",
        "summary": "results/pami_revision_stats/office_caltech_oriented_comm_5seed/multiseed_method_summary.csv",
        "target": "fedgeo_comm",
        "baseline": "fedavg",
    },
    {
        "dataset": "DomainNetMini",
        "setting": "action-gated multi-domain tail stress",
        "summary": "results/pami_revision_stats/domainnetmini_actiongate_tailrisk_vs_fedbn_stats/method_summary_with_ci.csv",
        "target": "fedgeo_full_fedbn",
        "baseline": "fedbn",
    },
    {
        "dataset": "BloodMNIST",
        "setting": "floor-constrained medical label skew",
        "summary": "results/pami_revision_stats/bloodmnist_floor25_vs_fedavg_stats/method_summary_with_ci.csv",
        "target": "fedgeo_comm",
        "baseline": "fedavg",
    },
    {
        "dataset": "CIFAR-100",
        "setting": "low-capacity label skew",
        "summary": "results/fedgeo_fedrisk_joint_tables/cifar100_label_skew_medium20_3seed_table.csv",
        "target": "fedgeo_full",
        "baseline": "fedavg",
        "legacy_columns": True,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze when FedGeo's geometry-actionability claim should hold.")
    parser.add_argument("--output-dir", default="results/pami_revision_stats/geometry_claim_conditions")
    parser.add_argument("--paper-table", default="paper/pami_submission/tables/tab_geometry_actionability_conditions.tex")
    args = parser.parse_args()

    rows = []
    for spec in COMPARISONS:
        summary = _read_summary(Path(spec["summary"]), legacy=bool(spec.get("legacy_columns", False)))
        target = summary[spec["target"]]
        baseline = summary[spec["baseline"]]
        row = _comparison_row(spec["dataset"], spec["setting"], target, baseline)
        rows.append(row)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "geometry_claim_conditions.csv", rows)
    _write_tex(Path(args.paper_table), rows)
    print(f"Wrote geometry claim condition report to {output_dir}")


def _read_summary(path: Path, legacy: bool = False) -> dict[str, dict[str, float | str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    out: dict[str, dict[str, float | str]] = {}
    for row in raw_rows:
        method = str(row["method"])
        if legacy:
            out[method] = {
                "method": method,
                "mean_acc": _float(row.get("mean_eval_acc_mean")),
                "worst_acc": _float(row.get("worst_client_acc_mean")),
                "worst_risk": _float(row.get("worst_client_risk_mean")),
                "conflict": _float(row.get("update_conflict_mean")),
                "geo_conflict": _float(row.get("d_geo_conflict_corr_mean")),
                "geo_risk": _float(row.get("d_geo_risk_corr_mean")),
                "coverage_risk": 0.0,
                "risk_geo": _float(row.get("risk_geo_corr_mean")),
                "comm": _float(row.get("comm_mean")),
                "active_cov": _float(row.get("comm_mean")),
            }
        else:
            out[method] = {
                "method": method,
                "mean_acc": _float(row.get("last_mean_eval_acc_mean")),
                "worst_acc": _float(row.get("last_worst_client_acc_mean")),
                "worst_risk": _float(row.get("last_worst_client_risk_mean")),
                "conflict": _float(row.get("mean_update_conflict_mean")),
                "geo_conflict": _float(row.get("mean_geo_update_conflict_corr_mean")),
                "geo_risk": _float(row.get("mean_geo_client_risk_corr_mean")),
                "coverage_risk": _float(row.get("mean_coverage_client_risk_corr_mean")),
                "risk_geo": _float(row.get("mean_risk_geo_score_client_risk_corr_mean")),
                "comm": _float(row.get("mean_comm_fraction_mean")),
                "active_cov": _float(row.get("mean_active_coverage_fraction_mean", row.get("mean_comm_fraction_mean"))),
            }
    return out


def _comparison_row(dataset: str, setting: str, target: dict[str, float | str], baseline: dict[str, float | str]) -> dict[str, str | float]:
    delta_mean = float(target["mean_acc"]) - float(baseline["mean_acc"])
    delta_worst = float(target["worst_acc"]) - float(baseline["worst_acc"])
    delta_risk = float(target["worst_risk"]) - float(baseline["worst_risk"])
    risk_signal = max(float(target["geo_risk"]), float(target["coverage_risk"]), float(target["risk_geo"]))
    mismatch = _mismatch_tags(target, baseline, delta_mean, delta_risk)
    status = _claim_status(float(target["geo_conflict"]), risk_signal, delta_mean, delta_worst, delta_risk, mismatch)
    return {
        "dataset": dataset,
        "setting": setting,
        "geo_conflict_corr": float(target["geo_conflict"]),
        "risk_signal_corr": risk_signal,
        "delta_mean_acc": delta_mean,
        "delta_worst_acc": delta_worst,
        "delta_worst_risk": delta_risk,
        "active_coverage": float(target["active_cov"]),
        "status": status,
        "mismatch_or_boundary": mismatch,
    }


def _mismatch_tags(
    target: dict[str, float | str],
    baseline: dict[str, float | str],
    delta_mean: float,
    delta_risk: float,
) -> str:
    tags = []
    near_floor = float(baseline["mean_acc"]) < 0.10
    if near_floor:
        tags.append("near-floor representation")
    if float(target["geo_conflict"]) < 0.0:
        tags.append("geometry-conflict mismatch")
    if max(float(target["geo_risk"]), float(target["coverage_risk"]), float(target["risk_geo"])) < -0.05:
        tags.append("orientation required")
    if float(baseline["worst_risk"]) < 0.08 and delta_risk >= -0.005 and not near_floor:
        tags.append("baseline-saturated")
    if float(target["comm"]) < 0.5 and float(target["active_cov"]) > 0.9:
        tags.append("active sparsity degenerate")
    if delta_mean < -0.05:
        tags.append("mean-tail tradeoff")
    if abs(delta_risk) < 0.005 and abs(float(target["worst_acc"]) - float(baseline["worst_acc"])) < 0.005:
        tags.append("low tail leverage")
    if not tags:
        tags.append("fits geometry-control setting")
    return "; ".join(tags)


def _claim_status(
    geo_conflict: float,
    risk_signal: float,
    delta_mean: float,
    delta_worst: float,
    delta_risk: float,
    mismatch: str,
) -> str:
    if geo_conflict >= 0.30 and delta_worst > 0.03 and delta_risk < -0.03 and delta_mean >= -0.02:
        return "strong support"
    if geo_conflict < 0.0 and delta_worst > 0.03 and delta_risk < -0.03 and delta_mean >= -0.02:
        return "gated support"
    if "mean-tail tradeoff" in mismatch and geo_conflict >= 0.30 and delta_worst > 0.03 and delta_risk < -0.03:
        return "tail-risk support"
    if geo_conflict >= 0.30 and risk_signal > 0.10 and delta_risk < -0.005:
        return "weak support"
    return "boundary"


def _write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_tex(path: Path, rows: list[dict[str, str | float]]) -> None:
    lines = [
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{p{0.13\\linewidth}p{0.18\\linewidth}rrrrp{0.13\\linewidth}p{0.22\\linewidth}}",
        "\\toprule",
        "Dataset & Setting & Geo-conf. & Risk-sig. & $\\Delta$Mean & $\\Delta$Risk & Status & Boundary readout \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']} & {row['setting']} & "
            f"{_fmt(row['geo_conflict_corr'])} & {_fmt(row['risk_signal_corr'])} & "
            f"{_fmt(row['delta_mean_acc'])} & {_fmt(row['delta_worst_risk'])} & "
            f"{row['status']} & {row['mismatch_or_boundary']} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _float(value: str | float | None) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _fmt(value: str | float) -> str:
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
