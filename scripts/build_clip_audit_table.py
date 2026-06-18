from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the CLIP feature-backbone audit table.")
    parser.add_argument(
        "--summary",
        default="results/pami_revision_stats/pacs_clip_vit_b16_geometry_audit_5seed/multiseed_method_summary.csv",
    )
    parser.add_argument("--output", default="paper/pami_submission/tables/tab_clip_audit.tex")
    args = parser.parse_args()

    rows = list(csv.DictReader(Path(args.summary).open("r", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"No rows in {args.summary}")
    row = rows[0]
    lines = [
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Backbone audit & Mean Acc & Worst Acc & Worst Risk & Conflict & $d_{geo}$--Conflict & $d_{geo}$--Risk & Partial Risk \\\\",
        "\\midrule",
        (
            "CLIP ViT-B/16 frozen + FedGeo-Diag & "
            f"{_fmt(row['last_mean_eval_acc_mean'])} & "
            f"{_fmt(row['last_worst_client_acc_mean'])} & "
            f"{_fmt(row['last_worst_client_risk_mean'])} & "
            f"{_fmt(row['mean_update_conflict_mean'])} & "
            f"{_fmt(row['mean_geo_update_conflict_corr_mean'])} & "
            f"{_fmt(row['mean_geo_client_risk_corr_mean'])} & "
            f"{_fmt(row['mean_geo_risk_partial_label_complexity_corr_mean'])} \\\\"
        ),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


def _fmt(value: str) -> str:
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
