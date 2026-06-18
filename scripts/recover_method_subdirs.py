"""Recover method subdirectories from root-level single-method resume outputs.

This is a maintenance helper for interrupted/resumed experiments. Older resume
commands that selected one method at a time could append multiple methods into
the seed root. The formal analysis scripts expect `run_root/method/*.csv`.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.diagnostics.hypothesis import generate_hypothesis_report


CSV_FILES = [
    "metrics.csv",
    "per_client_metrics.csv",
    "diagnostics.csv",
    "geometry.csv",
    "aggregation_weights.csv",
    "communication.csv",
]

ROOT_ARTIFACTS = [
    *CSV_FILES,
    "distance_matrix_round_last.npy",
    "update_conflict_round_last.npy",
    "hypothesis_report.md",
    "hypothesis_summary.csv",
    "geometry_outputs",
    "fedrisk_artifacts",
    "figures",
    "diagnostics",
    *[f"geometry_graph_round_{round_id}.npy" for round_id in range(100)],
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Split root-level method CSVs into method subdirectories.")
    parser.add_argument("--source", required=True, help="Directory containing root-level mixed CSV outputs.")
    parser.add_argument("--target", required=True, help="Run root where method subdirectories should be written.")
    parser.add_argument("--archive", default=None, help="Optional directory to move root-level artifacts into.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing per-method CSV files.")
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.target)
    if not source.exists():
        raise SystemExit(f"Missing source: {source}")
    target.mkdir(parents=True, exist_ok=True)

    methods = _split_csvs(source, target, overwrite=args.overwrite)
    for method in sorted(methods):
        method_dir = target / method
        config_src = target / "config.yaml"
        if not config_src.exists():
            config_src = source / "config.yaml"
        if config_src.exists() and not (method_dir / "config.yaml").exists():
            shutil.copy2(config_src, method_dir / "config.yaml")
        generate_hypothesis_report(method_dir)

    if args.archive:
        archive_root = Path(args.archive)
        archive_root.mkdir(parents=True, exist_ok=True)
        _archive_root_artifacts(source, archive_root)

    print(f"Recovered methods under {target}: {', '.join(sorted(methods))}")


def _split_csvs(source: Path, target: Path, *, overwrite: bool) -> set[str]:
    methods: set[str] = set()
    for name in CSV_FILES:
        path = source / name
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "method" not in reader.fieldnames:
                continue
            grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in reader:
                method = row.get("method", "").strip()
                if method:
                    grouped[method].append(row)
        for method, rows in grouped.items():
            if not rows:
                continue
            method_dir = target / method
            method_dir.mkdir(parents=True, exist_ok=True)
            (method_dir / "figures").mkdir(exist_ok=True)
            out_path = method_dir / name
            if out_path.exists() and not overwrite:
                continue
            with out_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            methods.add(method)
    return methods


def _archive_root_artifacts(source: Path, archive_root: Path) -> None:
    for item in ROOT_ARTIFACTS:
        src = source / item
        if not src.exists():
            continue
        dst = archive_root / item
        if dst.exists():
            dst = archive_root / f"{src.stem}_archived{src.suffix}"
        shutil.move(str(src), str(dst))


if __name__ == "__main__":
    main()
