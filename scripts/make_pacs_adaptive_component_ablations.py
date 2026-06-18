"""Generate PACS adaptive component ablation configs.

The configs keep the main PACS adaptive experimental setting fixed and change
one FedGeo-Full component at a time.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


BASE = Path("configs/pacs_pretrained_unfrozen_active_sparse30_pami_adaptive.yaml")
OUT_DIR = Path("configs/pami_component_ablations")


def main() -> None:
    with BASE.open("r", encoding="utf-8") as handle:
        base = yaml.safe_load(handle)

    ablations = {
        "no_proto_reg": _no_proto_reg,
        "no_guarded_dro": _no_guarded_dro,
        "no_alignment_guard": _no_alignment_guard,
        "no_adaptive_comm": _no_adaptive_comm,
        "no_protected_layers": _no_protected_layers,
        "no_risk_control_signal": _no_risk_control_signal,
        "agg_enabled": _agg_enabled,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for name, mutate in ablations.items():
        cfg = copy.deepcopy(base)
        cfg.setdefault("run", {})["name"] = f"pacs_pami_component_{name}"
        cfg.setdefault("run", {})["always_use_method_subdirs"] = True
        cfg["methods"] = ["fedgeo_full"] if name != "agg_enabled" else ["fedgeo_agg"]
        mutate(cfg)
        path = OUT_DIR / f"{name}.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        written.append(path)

    for path in written:
        print(path)


def _no_proto_reg(cfg: dict) -> None:
    cfg.setdefault("fedgeo", {})["proto_reg_lambda"] = 0.0


def _no_guarded_dro(cfg: dict) -> None:
    cfg.setdefault("fedgeo", {})["guarded_dro_rho"] = 0.0


def _no_alignment_guard(cfg: dict) -> None:
    cfg.setdefault("fedgeo", {})["alignment_guard_enabled"] = False


def _no_adaptive_comm(cfg: dict) -> None:
    fedgeo = cfg.setdefault("fedgeo", {})
    base_fraction = cfg.setdefault("communication", {}).get("total_fraction", 0.3)
    fedgeo["communication_warmup_rounds"] = 0
    fedgeo["communication_warmup_fraction"] = base_fraction
    fedgeo["communication_guard_fraction"] = base_fraction


def _no_protected_layers(cfg: dict) -> None:
    cfg.setdefault("communication", {})["protected_layers"] = {"fedgeo_full": []}


def _no_risk_control_signal(cfg: dict) -> None:
    fedgeo = cfg.setdefault("fedgeo", {})
    fedgeo["risk_control"] = {
        "novelty_weight": 0.0,
        "coverage_weight": 0.0,
        "risk_geo_weight": 0.0,
        "previous_risk_weight": 0.0,
        "label_support_weight": 0.0,
        "margin_weight": 0.0,
        "conflict_weight": 0.0,
        "label_breadth_weight": 0.0,
    }
    fedgeo["guarded_dro_rho"] = 0.0
    fedgeo["proto_reg_lambda"] = 0.0
    fedgeo["risk_control_communication_weight"] = 0.0


def _agg_enabled(cfg: dict) -> None:
    fedgeo = cfg.setdefault("fedgeo", {})
    fedgeo["agg_gamma"] = 1.0
    fedgeo["fair_gamma"] = 0.0
    fedgeo["proto_reg_lambda"] = 0.0
    fedgeo["guarded_dro_rho"] = 0.0
    fedgeo["alignment_guard_enabled"] = False
    fedgeo["risk_control_communication_weight"] = 0.0


if __name__ == "__main__":
    main()
