"""Generate FedGeo geometry-distance ablation configs from a base YAML."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


ABLATIONS = {
    "label_only": {"proto": 0.0, "cov": 0.0, "radius": 0.0, "uncertainty": 0.0, "label": 1.0, "missing": 0.0},
    "proto_only": {"proto": 1.0, "cov": 0.0, "radius": 0.0, "uncertainty": 0.0, "label": 0.0, "missing": 0.0},
    "proto_label": {"proto": 1.0, "cov": 0.0, "radius": 0.0, "uncertainty": 0.0, "label": 0.5, "missing": 0.0},
    "proto_cov": {"proto": 1.0, "cov": 0.2, "radius": 0.0, "uncertainty": 0.0, "label": 0.0, "missing": 0.0},
    "proto_cov_radius": {"proto": 1.0, "cov": 0.2, "radius": 0.2, "uncertainty": 0.0, "label": 0.0, "missing": 0.0},
    "no_uncertainty": {"proto": 1.0, "cov": 0.2, "radius": 0.2, "uncertainty": 0.0, "label": 0.5, "missing": 1.0},
    "no_missing": {"proto": 1.0, "cov": 0.2, "radius": 0.2, "uncertainty": 0.2, "label": 0.5, "missing": 0.0},
    "full": {"proto": 1.0, "cov": 0.2, "radius": 0.2, "uncertainty": 0.2, "label": 0.5, "missing": 1.0},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate geometry ablation YAML configs.")
    parser.add_argument("--base", default="configs/pacs_pretrained_unfrozen_active_sparse30_geometry_ablation.yaml")
    parser.add_argument("--output-dir", default="configs/pami_geometry_ablations")
    args = parser.parse_args()

    base_path = Path(args.base)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with base_path.open("r", encoding="utf-8") as handle:
        base_config = yaml.safe_load(handle)

    written = []
    for name, weights in ABLATIONS.items():
        config = copy.deepcopy(base_config)
        config.setdefault("run", {})["name"] = f"{base_config['run']['name']}_{name}"
        config.setdefault("geometry", {})["distance_weights"] = weights
        config.setdefault("methods", ["fedgeo_full"])
        path = output_dir / f"{name}.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        written.append(path)

    print("Wrote geometry ablation configs:")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
