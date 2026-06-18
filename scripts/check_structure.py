"""Dependency-light structural checks for the FedGeo source tree."""

from __future__ import annotations

import compileall
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    ok = compileall.compile_dir(ROOT / "fedgeo", quiet=1)
    if not ok:
        raise SystemExit(1)
    required = [
        ROOT / "configs" / "debug.yaml",
        ROOT / "README.md",
        ROOT / "requirements.txt",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"Missing required files: {missing}")
    print("FedGeo structural checks passed.")


if __name__ == "__main__":
    main()
