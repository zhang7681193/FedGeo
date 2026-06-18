"""Command line entrypoint for FedGeo experiments."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from fedgeo.config import ensure_run_dir, get_cfg, load_config
from fedgeo.data import build_federated_datasets
from fedgeo.fl import FederatedClient, FederatedServer
from fedgeo.models import build_model
from fedgeo.seed import seed_everything


def build_clients(config) -> list[FederatedClient]:
    train_subsets, test_subsets = build_federated_datasets(config)
    return [
        FederatedClient(client_id=i, train_dataset=train_subsets[i], test_dataset=test_subsets[i], config=config)
        for i in range(len(train_subsets))
    ]


def run_experiment(
    config_path: str | Path,
    seed_override: int | None = None,
    run_name_suffix: str | None = None,
    method_override: list[str] | None = None,
) -> None:
    config = load_config(config_path)
    if seed_override is not None:
        config.setdefault("run", {})["seed"] = int(seed_override)
    if run_name_suffix:
        config.setdefault("run", {})["name"] = f"{config.get('run', {}).get('name', 'fedgeo_run')}_{run_name_suffix}"
    if method_override:
        config["methods"] = method_override
    base_seed = int(config.get("run", {}).get("seed", 0))
    seed_everything(base_seed)
    methods = list(config.get("methods", ["fedavg"]))
    expected_rounds = int(get_cfg(config, "training.rounds", 5))
    skip_completed = bool(get_cfg(config, "run.skip_completed", False))
    base_model = build_model(config)
    clients = build_clients(config)

    for method in methods:
        seed_everything(base_seed)
        run_dir = ensure_run_dir(config, method_name=method)
        existing_rounds = _existing_round_count(run_dir)
        if existing_rounds:
            if skip_completed and existing_rounds == expected_rounds:
                print(f"Skipping completed run: {run_dir} ({existing_rounds} rounds)")
                continue
            if skip_completed:
                raise RuntimeError(
                    f"Refusing to append to incomplete or overlong run {run_dir}: "
                    f"found {existing_rounds} metrics rows, expected {expected_rounds}. "
                    "Move/archive the method directory before rerunning."
                )
        _write_config_copy(config, run_dir / "config.yaml")
        model = copy.deepcopy(base_model)
        server = FederatedServer(model=model, clients=clients, config=config, method=method, run_dir=run_dir)
        server.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FedGeo FL experiments.")
    parser.add_argument("--config", type=str, default="configs/debug.yaml", help="Path to a YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override one seed.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Run a seed sweep, e.g. --seeds 0 1 2.")
    parser.add_argument("--methods", type=str, nargs="*", default=None, help="Override configured method list.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds:
        for seed in args.seeds:
            run_experiment(
                args.config,
                seed_override=seed,
                run_name_suffix=f"seed{seed}",
                method_override=args.methods,
            )
    else:
        run_experiment(args.config, seed_override=args.seed, method_override=args.methods)


def _write_config_copy(config: dict, path: Path) -> None:
    import yaml

    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def _existing_round_count(run_dir: Path) -> int:
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        return 0
    with metrics_path.open("r", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in handle) - 1)


if __name__ == "__main__":
    main()
