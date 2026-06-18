from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.config import load_config
from fedgeo.train import run_experiment


def _parse_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    node = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one FedGeo method with small config overrides.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-name-suffix", required=True)
    parser.add_argument("--set", action="append", default=[], dest="sets", help="Dotted override, e.g. a.b=1e-3")
    parser.add_argument("--write-config", type=str, default=None, help="Write the resolved config and exit.")
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault("run", {})["name"] = f"{config.get('run', {}).get('name', 'fedgeo_run')}_{args.run_name_suffix}"
    config.setdefault("run", {})["skip_completed"] = True
    config["methods"] = [args.method]
    for item in args.sets:
        if "=" not in item:
            raise ValueError(f"Override must use key=value form: {item}")
        key, raw_value = item.split("=", 1)
        _set_dotted(config, key, _parse_value(raw_value))

    if args.write_config:
        path = Path(args.write_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        print(path)
        return

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        run_experiment(path, seed_override=args.seed)


if __name__ == "__main__":
    main()
