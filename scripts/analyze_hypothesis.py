"""Generate or refresh a FedGeo hypothesis support report for a run directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.diagnostics import generate_hypothesis_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FedGeo hypothesis support report.")
    parser.add_argument("run_dir", type=str, help="Run directory containing diagnostics.csv.")
    args = parser.parse_args()
    result = generate_hypothesis_report(args.run_dir)
    print(result)


if __name__ == "__main__":
    main()
