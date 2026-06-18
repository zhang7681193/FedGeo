"""Build PACS signature-component ablation tables from completed FedGeo runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, pstdev


VARIANTS = [
    ("label_only", "Label-only", False, False, False, False, True, False),
    ("proto_only", "Prototype-only", True, False, False, False, False, False),
    ("proto_label", "Prototype+label", True, False, False, False, True, False),
    ("proto_cov", "Prototype+variance", True, True, False, False, False, False),
    ("proto_cov_radius", "Prototype+variance+radius", True, True, True, False, False, False),
    ("no_uncertainty", "No uncertainty", True, True, True, False, True, True),
    ("no_missing", "No missing penalty", True, True, True, True, True, False),
    ("full", "Full signature", True, True, True, True, True, True),
]

METRICS = [
    "last_mean_eval_acc",
    "last_worst_client_acc",
    "last_worst_client_risk",
    "mean_update_conflict",
    "mean_geo_update_conflict_corr",
    "mean_active_coverage_fraction",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build signature-component ablation summary.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--output-dir",
        default="results/pami_revision_stats/geometry_signature_ablation_summary",
    )
    parser.add_argument(
        "--paper-table",
        default="paper/nn_submission/tables/tab_geometry_signature_ablation.tex",
    )
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for key, label, proto, var, radius, unc, label_hist, missing_penalty in VARIANTS:
        seed_rows = []
        for seed in args.seeds:
            run_root = results_root / f"pacs_pretrained_unfrozen_active_sparse30_geometry_ablation_{key}_seed{seed}"
            comparison_path = run_root / "method_comparison.csv"
            if not comparison_path.exists():
                missing.append(str(comparison_path))
                continue
            method_row = _read_single_method_row(comparison_path)
            if method_row:
                seed_rows.append(method_row)
        if not seed_rows:
            continue
        row = {
            "variant": key,
            "label": label,
            "prototype": proto,
            "variance": var,
            "radius": radius,
            "uncertainty": unc,
            "label_histogram": label_hist,
            "missing_penalty": missing_penalty,
            "num_seeds": len(seed_rows),
            "seeds": ",".join(row.get("seed", "") for row in seed_rows),
        }
        for metric in METRICS:
            values = [_float(row.get(metric, "")) for row in seed_rows]
            values = [value for value in values if value == value]
            row[f"{metric}_mean"] = mean(values) if values else 0.0
            row[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0
        rows.append(row)

    _write_csv(output_dir / "geometry_signature_ablation_summary.csv", rows)
    _write_markdown(output_dir / "geometry_signature_ablation_report.md", rows, missing)
    _write_tex(Path(args.paper_table), rows)
    print(f"Wrote signature ablation summary to {output_dir}")
    print(f"Wrote paper table to {args.paper_table}")
    if missing:
        print(f"Missing {len(missing)} seed comparisons; see report.")


def _read_single_method_row(path: Path) -> dict[str, str] | None:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    for row in rows:
        if row.get("method") == "fedgeo_full":
            return row
    return rows[0]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, object]], missing: list[str]) -> None:
    lines = [
        "# Geometry Signature Ablation Summary",
        "",
        "This table isolates which ClientVisualSignature components are used by the geometry distance.",
        "",
        "| Variant | Seeds | Mean Acc | Worst Acc | Worst Risk | Conflict | dgeo-conflict | Active Cov. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {num_seeds} | {mean_acc:.4f} | {worst_acc:.4f} | {risk:.4f} | {conflict:.4f} | {geo_conflict:.4f} | {active:.4f} |".format(
                label=row["label"],
                num_seeds=row["num_seeds"],
                mean_acc=row["last_mean_eval_acc_mean"],
                worst_acc=row["last_worst_client_acc_mean"],
                risk=row["last_worst_client_risk_mean"],
                conflict=row["mean_update_conflict_mean"],
                geo_conflict=row["mean_geo_update_conflict_corr_mean"],
                active=row["mean_active_coverage_fraction_mean"],
            )
        )
    if missing:
        lines.extend(["", "## Missing Comparisons", ""])
        lines.extend(f"- `{item}`" for item in missing)
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_tex(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\scriptsize",
        r"\begin{tabular}{lccccccrrrr}",
        r"\toprule",
        r"Variant & Proto & Var. & Rad. & Unc. & Label & Miss. & Mean Acc. & Worst Acc. & Worst Risk & $d_{geo}$--Conflict \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} & {:.4f} & {:.4f} & {:.4f} & {:.4f} \\\\".format(
                str(row["label"]).replace("_", r"\_"),
                _tick(row["prototype"]),
                _tick(row["variance"]),
                _tick(row["radius"]),
                _tick(row["uncertainty"]),
                _tick(row["label_histogram"]),
                _tick(row["missing_penalty"]),
                row["last_mean_eval_acc_mean"],
                row["last_worst_client_acc_mean"],
                row["last_worst_client_risk_mean"],
                row["mean_geo_update_conflict_corr_mean"],
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _tick(value: object) -> str:
    return r"\checkmark" if bool(value) else "--"


def _float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
