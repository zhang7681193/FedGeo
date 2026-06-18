"""Build supplement audit tables for the PACS 10-seed core comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delta-csv",
        default="results/pami_revision_stats/pacs_pami_adaptive_core_10seed/core_10seed_paired_deltas.csv",
    )
    parser.add_argument(
        "--manifest-csv",
        default="results/pami_revision_stats/pacs_pami_adaptive_core_10seed/pacs_core_10seed_audit_manifest.csv",
    )
    parser.add_argument(
        "--per-seed-tex",
        default="paper/pami_submission/tables/tab_pacs_core_10seed_per_seed.tex",
    )
    parser.add_argument(
        "--manifest-tex",
        default="paper/pami_submission/tables/tab_pacs_core_10seed_audit_manifest.tex",
    )
    args = parser.parse_args()

    rows = _read_csv(Path(args.delta_csv))
    _write_text(Path(args.per_seed_tex), _render_per_seed(rows))

    manifest = _build_manifest(rows)
    _write_csv(Path(args.manifest_csv), manifest)
    _write_text(Path(args.manifest_tex), _render_manifest())
    print(f"Wrote {args.per_seed_tex}")
    print(f"Wrote {args.manifest_tex}")
    print(f"Wrote {args.manifest_csv}")


def _render_per_seed(rows: list[dict[str, str]]) -> str:
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{rrrrrr}",
        "\\toprule",
        "Seed & $\\Delta$Mean & $\\Delta$Worst & $\\Delta$Risk & $\\Delta$Conflict & FedGeo Active Cov. \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['seed']} & "
            f"{_fmt(row['delta_last_mean_eval_acc'])} & "
            f"{_fmt(row['delta_last_worst_client_acc'])} & "
            f"{_fmt(row['delta_last_worst_client_risk'])} & "
            f"{_fmt(row['delta_mean_update_conflict'])} & "
            f"{_fmt(row['fedgeo_full_mean_active_coverage_fraction'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _render_manifest() -> str:
    return "\n".join(
        [
            "\\scriptsize",
            "\\begin{tabular}{lll}",
            "\\toprule",
            "File type & Path template & Purpose \\\\",
            "\\midrule",
            "Round metrics & \\texttt{results/pacs\\_...\\_seed\\{s\\}/\\{m\\}/metrics.csv} & Aggregate accuracy/risk by round \\\\",
            "Per-client metrics & \\texttt{results/pacs\\_...\\_seed\\{s\\}/\\{m\\}/per\\_client\\_metrics.csv} & Client-wise accuracy and risk \\\\",
            "Diagnostics & \\texttt{results/pacs\\_...\\_seed\\{s\\}/\\{m\\}/diagnostics.csv} & Conflict and geometry correlations \\\\",
            "Communication & \\texttt{results/pacs\\_...\\_seed\\{s\\}/\\{m\\}/communication.csv} & Sparse budget and active coverage \\\\",
            "Geometry outputs & \\texttt{results/pacs\\_...\\_seed\\{s\\}/\\{m\\}/geometry\\_outputs/} & Signatures, graphs, prototypes \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ]
    )


def _build_manifest(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        seed = row["seed"]
        for method in ("fedavg", "fedgeo_full"):
            root = Path(f"results/pacs_pretrained_unfrozen_active_sparse30_pami_adaptive_seed{seed}") / method
            out.append(
                {
                    "seed": seed,
                    "method": method,
                    "metrics": str(root / "metrics.csv"),
                    "per_client_metrics": str(root / "per_client_metrics.csv"),
                    "diagnostics": str(root / "diagnostics.csv"),
                    "communication": str(root / "communication.csv"),
                    "geometry_outputs": str(root / "geometry_outputs"),
                    "distance_matrix_round_last": str(root / "distance_matrix_round_last.npy"),
                    "update_conflict_round_last": str(root / "update_conflict_round_last.npy"),
                }
            )
    return out


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fmt(value: str) -> str:
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
