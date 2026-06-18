"""Configuration loading utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a plain dictionary."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guidance
        raise RuntimeError("PyYAML is required to load FedGeo configs.") from exc

    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must contain a mapping at top level.")
    return data


def deep_update(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mapping objects without mutating either."""
    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def get_cfg(config: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Read a dotted config path from a nested mapping."""
    node: Any = config
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def ensure_run_dir(config: Mapping[str, Any], method_name: str | None = None) -> Path:
    """Create and return the output directory for a run or method subrun."""
    output_root = Path(str(get_cfg(config, "run.output_root", "results")))
    run_name = str(get_cfg(config, "run.name", "fedgeo_run"))
    methods = list(get_cfg(config, "methods", []) or [])
    always_method_subdirs = bool(get_cfg(config, "run.always_use_method_subdirs", False))
    run_dir = output_root / run_name
    if method_name and (always_method_subdirs or len(methods) > 1):
        run_dir = run_dir / method_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    return run_dir
