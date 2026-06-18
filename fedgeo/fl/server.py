"""Federated server orchestration."""

from __future__ import annotations

import copy
import csv
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import trange

from fedgeo.config import get_cfg
from fedgeo.diagnostics.metrics import (
    accuracy_drop,
    client_risk,
    drift_norms,
    partial_corr,
    pearson_corr,
    update_conflict_matrix,
    update_cosine_matrix,
)
from fedgeo.diagnostics.hypothesis import generate_hypothesis_report
from fedgeo.fl.aggregation import aggregate_dense, aggregate_sparse, apply_update, fedgeo_weights, sample_weights
from fedgeo.fl.client import FederatedClient
from fedgeo.fl.communication import base_method_name, canonical_method_name, sparsify_updates
from fedgeo.fl.state import ClientUpdate
from fedgeo.fedrisk_artifacts import export_fedrisk_model_outputs
from fedgeo.geometry import (
    build_geometry_graph,
    compute_coverage_deficit_scores,
    compute_distance_matrix,
    compute_feature_energy_deficit_scores,
    compute_novelty_scores,
    compute_risk_geometry_scores,
    export_geometry_graph,
    export_round_geometry_outputs,
    export_signatures_csv_with_metadata,
    graph_summary,
)
from fedgeo.geometry.distances import upper_triangle_pairs
from fedgeo.utils.logging import CSVLogger, save_matrix
from fedgeo.utils.params import clone_state_dict, subtract_state_dicts
from fedgeo.utils.plotting import plot_graph_evolution, plot_heatmap, plot_scatter


class FederatedServer:
    """Coordinates clients, geometry diagnostics, and aggregation."""

    def __init__(
        self,
        model: torch.nn.Module,
        clients: list[FederatedClient],
        config: Mapping[str, Any],
        method: str,
        run_dir: str | Path,
    ) -> None:
        self.model = model
        self.clients = clients
        self.config = config
        self.method = canonical_method_name(method)
        self.base_method = base_method_name(self.method)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "figures").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
        self.device = _resolve_device(str(get_cfg(config, "run.device", "auto")))
        self.num_classes = int(get_cfg(config, "data.num_classes", get_cfg(config, "model.num_classes", 10)))
        self.metrics_logger = CSVLogger(self.run_dir / "metrics.csv")
        self.diagnostics_logger = CSVLogger(self.run_dir / "diagnostics.csv")
        self.weights_logger = CSVLogger(self.run_dir / "aggregation_weights.csv")
        self.communication_logger = CSVLogger(self.run_dir / "communication.csv")
        self.pareto_gate_logger = CSVLogger(self.run_dir / "pareto_gate.csv")
        self.geometry_orientation_logger = CSVLogger(self.run_dir / "geometry_orientation.csv")
        self.geometry_actionability_logger = CSVLogger(self.run_dir / "geometry_actionability.csv")
        self.log_metadata = {
            "method": self.method,
            "seed": int(get_cfg(config, "run.seed", 0)),
            "dataset": str(get_cfg(config, "data.dataset", "unknown")),
            "heterogeneity": _heterogeneity_setting(config),
        }
        self.previous_client_acc: np.ndarray | None = None
        self.previous_global_state = clone_state_dict(model.state_dict())
        self.graph_history: list[dict[str, float]] = []
        self.eval_history: list[dict[str, float]] = []
        self.previous_class_error: np.ndarray | None = None
        self.bn_state_keys = _batchnorm_state_keys(self.model)
        self.client_bn_states: dict[int, dict[str, torch.Tensor]] = {}
        self.parameter_state_keys = {name for name, _param in self.model.named_parameters()}
        self.scaffold_global_control = _zero_parameter_state(self.model)
        self.scaffold_client_controls: dict[int, dict[str, torch.Tensor]] = {}
        self.server_optimizer_step = 0
        self.server_optimizer_m: dict[str, torch.Tensor] = {}
        self.server_optimizer_v: dict[str, torch.Tensor] = {}

    def run(self) -> None:
        self.model.to(self.device)
        rounds = int(get_cfg(self.config, "training.rounds", 5))
        for round_id in trange(rounds, desc=f"{self.method} rounds"):
            selected_clients = self._select_clients(round_id)
            signatures, distance_matrix, graph, novelty, coverage, risk_geo = self._compute_geometry(
                round_id,
                selected_clients,
            )
            performance_risk = self._previous_risk_scores(selected_clients)
            margin_deficit = self._margin_deficit_scores(selected_clients)
            label_support_prior = self._label_support_from_previous(signatures)
            label_breadth_risk = 1.0 - _normalize(_label_complexity_scores(signatures))
            novelty_control, coverage_control, risk_geo_control, orientation_info = self._orient_geometry_controls(
                round_id=round_id,
                novelty=novelty,
                coverage=coverage,
                risk_geo=risk_geo,
                performance_risk=performance_risk,
            )
            risk_control_pre = self._risk_control_signal(
                novelty=novelty_control,
                coverage=coverage_control,
                risk_geo=risk_geo_control,
                performance_risk=performance_risk,
                label_support_risk=label_support_prior,
                margin_deficit=margin_deficit,
                conflict_participation=None,
                label_breadth_risk=label_breadth_risk,
            )
            proto_anchors = self._build_proto_anchors(signatures, graph)
            proto_lambdas = self._proto_reg_lambdas(risk_control_pre)

            updates = []
            for idx, client in enumerate(selected_clients):
                optimizer_overrides = self._client_optimizer_overrides()
                update = client.train(
                    self.model,
                    self.device,
                    fedprox_mu=self._fedprox_mu(),
                    proto_anchors=proto_anchors.get(client.client_id),
                    proto_reg_lambda=float(proto_lambdas[idx]) if idx < proto_lambdas.size else 0.0,
                    state_overrides=self._client_bn_state(client.client_id),
                    return_state=self._uses_fedbn(),
                    scaffold_global_control=self.scaffold_global_control if self._uses_scaffold() else None,
                    scaffold_client_control=self._client_scaffold_control(client.client_id),
                    **optimizer_overrides,
                )
                if self._uses_fedbn():
                    self._store_client_bn_state(update)
                    self._zero_fedbn_delta(update)
                updates.append(update)
            dense_updates = [copy.deepcopy(update.delta) for update in updates]
            cosine_matrix = update_cosine_matrix(dense_updates)
            conflict_matrix = update_conflict_matrix(dense_updates)
            drift = drift_norms(dense_updates)
            conflict_participation = _mean_offdiag_per_client(conflict_matrix)
            actionability_info = self._geometry_actionability_control(round_id, distance_matrix, conflict_matrix)
            actionability_scale = float(actionability_info.get("scale", 1.0))
            risk_control_signal = self._risk_control_signal(
                novelty=novelty_control,
                coverage=coverage_control,
                risk_geo=risk_geo_control,
                performance_risk=performance_risk,
                label_support_risk=label_support_prior,
                margin_deficit=margin_deficit,
                conflict_participation=conflict_participation,
                label_breadth_risk=label_breadth_risk,
            )

            difficulty = None
            difficulty_len = _first_length(novelty_control, coverage_control, risk_geo_control)
            if difficulty_len > 0:
                difficulty = np.zeros(difficulty_len, dtype=float)
                difficulty_mass = 0.0
                if novelty_control is not None:
                    difficulty = difficulty + _normalize(novelty_control)
                    difficulty_mass += 1.0
                coverage_weight = float(get_cfg(self.config, "communication.difficulty_coverage_weight", 1.0))
                risk_geo_weight = float(get_cfg(self.config, "communication.difficulty_risk_geo_weight", 0.0))
                if coverage_control is not None and coverage_weight > 0.0:
                    difficulty = difficulty + coverage_weight * _normalize(coverage_control)
                    difficulty_mass += coverage_weight
                if risk_geo_control is not None and risk_geo_weight > 0.0:
                    difficulty = difficulty + risk_geo_weight * _normalize(risk_geo_control)
                    difficulty_mass += risk_geo_weight
                history_comm_weight = float(get_cfg(self.config, "fedgeo.communication_history_risk_weight", 0.0))
                if performance_risk is not None and history_comm_weight > 0.0:
                    difficulty = difficulty + history_comm_weight * _normalize(performance_risk)
                    difficulty_mass += history_comm_weight
                risk_control_comm_weight = float(self._fedgeo_cfg("risk_control_communication_weight", 0.0))
                if risk_control_comm_weight > 0.0 and risk_control_signal is not None:
                    difficulty = difficulty + risk_control_comm_weight * _normalize(risk_control_signal)
                    difficulty_mass += risk_control_comm_weight
                if difficulty_mass > 0.0:
                    difficulty = difficulty / difficulty_mass
                if actionability_scale < 1.0 and bool(self._fedgeo_cfg("actionability_gate_communication_enabled", False)):
                    fallback = risk_control_signal if risk_control_signal is not None else performance_risk
                    fallback = _as_length(fallback, difficulty_len)
                    if fallback is not None:
                        difficulty = actionability_scale * difficulty + (1.0 - actionability_scale) * _normalize(fallback)

            control = self._fedgeo_control(round_id, rounds)
            communication_config = self._communication_config_for_round(round_id, control)
            prev_delta = subtract_state_dicts(clone_state_dict(self.model.state_dict()), self.previous_global_state)
            communication_rows = sparsify_updates(
                updates=updates,
                method=self.method,
                config=communication_config,
                difficulty=difficulty,
                previous_global_delta=prev_delta,
            )
            for row in communication_rows:
                row.update(self.log_metadata)
                row["round"] = round_id
                row["adaptive_total_fraction"] = float(
                    get_cfg(communication_config, "communication.total_fraction", get_cfg(self.config, "communication.total_fraction", 1.0))
                )
                row["communication_guard_active"] = control["guard_active"]
                self.communication_logger.log(row)

            weights = fedgeo_weights(
                updates=updates,
                method=self.method,
                novelty=novelty_control,
                coverage_deficit=coverage_control,
                graph=graph,
                risk_geo_score=risk_geo_control,
                performance_risk=performance_risk,
                risk_control_signal=risk_control_signal,
                agg_gamma=float(self._fedgeo_cfg("agg_gamma", 1.0)) * control["scale"] * actionability_scale,
                fair_gamma=float(self._fedgeo_cfg("fair_gamma", 1.0)) * control["scale"],
                fair_coverage_weight=float(self._fedgeo_cfg("fair_coverage_weight", 1.0)) * actionability_scale,
                fair_risk_geo_weight=float(self._fedgeo_cfg("fair_risk_geo_weight", 0.0)) * actionability_scale,
                fair_novelty_weight=float(self._fedgeo_cfg("fair_novelty_weight", 0.0)) * actionability_scale,
                performance_risk_weight=float(self._fedgeo_cfg("performance_risk_weight", 0.0)),
                max_weight_ratio=self._fedgeo_cfg("max_weight_ratio", None),
                max_client_weight=self._fedgeo_cfg("max_client_weight", None),
                anchor_alpha=control["anchor_alpha"],
                qffl_q=float(get_cfg(self.config, "method_defaults.qffl_q", 1.0)),
                guarded_dro_rho=float(self._fedgeo_cfg("guarded_dro_rho", 0.0)) * control["scale"],
                risk_floor_min_ratio=self._fedgeo_cfg("risk_floor_min_ratio", None),
                risk_floor_quantile=float(self._fedgeo_cfg("risk_floor_quantile", 0.75)),
                alignment_guard_enabled=bool(self._fedgeo_cfg("alignment_guard_enabled", False)),
                alignment_guard_epsilon=float(self._fedgeo_cfg("alignment_guard_epsilon", 0.0)),
                alignment_guard_quantile=float(self._fedgeo_cfg("alignment_guard_quantile", 0.75)),
                alignment_guard_steps=int(self._fedgeo_cfg("alignment_guard_steps", 8)),
                alignment_guard_mean_min_cosine=self._fedgeo_cfg("alignment_guard_mean_min_cosine", None),
                alignment_guard_tail_min_cosine=self._fedgeo_cfg("alignment_guard_tail_min_cosine", None),
                alignment_guard_mean_progress_ratio=self._fedgeo_cfg("alignment_guard_mean_progress_ratio", None),
            )
            weights, pareto_info = self._pareto_gate_weights(updates, weights, round_id)
            for idx, (update, weight) in enumerate(zip(updates, weights)):
                self.weights_logger.log(
                    {
                        **self.log_metadata,
                        "round": round_id,
                        "client_id": update.client_id,
                        "num_samples": update.num_samples,
                        "aggregation_weight": float(weight),
                        "fedprox_mu": update.train_metrics.get("fedprox_mu", 0.0),
                        "local_lr": update.train_metrics.get("local_lr", ""),
                        "local_momentum": update.train_metrics.get("local_momentum", ""),
                        "control_scale": control["scale"],
                        "warmup_scale": control["warmup_scale"],
                        "guard_scale": control["guard_scale"],
                        "guard_active": control["guard_active"],
                        "anchor_alpha": control["anchor_alpha"],
                        "performance_risk": float(performance_risk[idx]) if performance_risk is not None else 0.0,
                        "risk_control_signal": float(risk_control_signal[idx]) if risk_control_signal is not None and idx < len(risk_control_signal) else 0.0,
                        "margin_deficit": float(margin_deficit[idx]) if idx < len(margin_deficit) else 0.0,
                        "label_support_prior": float(label_support_prior[idx]) if idx < len(label_support_prior) else 0.0,
                        "conflict_participation": float(conflict_participation[idx]) if idx < len(conflict_participation) else 0.0,
                        "proto_reg_lambda": update.train_metrics.get("proto_reg_lambda", 0.0),
                        "proto_reg_loss": update.train_metrics.get("proto_reg_loss", 0.0),
                        "pareto_gate_beta": pareto_info.get("selected_beta", ""),
                        "pareto_gate_score": pareto_info.get("selected_score", ""),
                        "pareto_gate_base_worst_risk": pareto_info.get("base_worst_risk", ""),
                        "pareto_gate_selected_worst_risk": pareto_info.get("selected_worst_risk", ""),
                        "orientation_novelty_mode": orientation_info.get("novelty_mode", ""),
                        "orientation_coverage_mode": orientation_info.get("coverage_mode", ""),
                        "orientation_risk_geo_mode": orientation_info.get("risk_geo_mode", ""),
                        "geometry_actionability_corr": actionability_info.get("geo_conflict_corr", ""),
                        "geometry_actionability_scale": actionability_info.get("scale", ""),
                        "geometry_actionability_mode": actionability_info.get("mode", ""),
                    }
                )

            if self._uses_scaffold():
                self._update_scaffold_controls(updates, weights)
            aggregate = aggregate_sparse(updates, weights) if any(update.mask is not None for update in updates) else aggregate_dense(updates, weights)
            self.previous_global_state = clone_state_dict(self.model.state_dict())
            self._apply_global_update(aggregate)
            self._export_fedrisk_artifacts(round_id)

            eval_rows = self._evaluate_clients(round_id)
            current_acc = np.asarray([row["eval_acc"] for row in eval_rows], dtype=float)
            drops_all = accuracy_drop(self.previous_client_acc, current_acc)
            risks_all = client_risk(current_acc)
            self.previous_client_acc = current_acc
            if current_acc.size:
                self.eval_history.append(
                    {
                        "mean_eval_acc": float(np.mean(current_acc)),
                        "worst_client_risk": float(np.max(risks_all)) if risks_all.size else 0.0,
                    }
                )
            selected_ids = [update.client_id for update in updates]
            drops = _select_client_values(selected_ids, eval_rows, drops_all)
            risks = _select_client_values(selected_ids, eval_rows, risks_all)
            class_error = self._evaluate_global_class_error() if eval_rows else np.empty(0, dtype=float)
            if class_error.size:
                self.previous_class_error = class_error
            label_support_risks = _label_support_risk(signatures, class_error)
            label_complexity = _label_complexity_scores(signatures)

            self._log_round_metrics(
                round_id=round_id,
                updates=updates,
                signatures=signatures,
                distance_matrix=distance_matrix,
                graph=graph,
                novelty=novelty,
                coverage=coverage,
                risk_geo=risk_geo,
                cosine_matrix=cosine_matrix,
                conflict_matrix=conflict_matrix,
                drift=drift,
                eval_rows=eval_rows,
                drops=drops,
                risks=risks,
                label_support_risks=label_support_risks,
                label_complexity=label_complexity,
                all_risks=risks_all,
            )
            self._save_round_diagnostics(
                round_id=round_id,
                updates=updates,
                distance_matrix=distance_matrix,
                cosine_matrix=cosine_matrix,
                conflict_matrix=conflict_matrix,
                drift=drift,
                novelty=novelty,
                coverage=coverage,
                risk_geo=risk_geo,
                risks=risks,
                label_support_risks=label_support_risks,
                label_complexity=label_complexity,
            )

            if round_id == rounds - 1:
                if distance_matrix is not None:
                    save_matrix(self.run_dir / "distance_matrix_round_last.npy", distance_matrix)
                save_matrix(self.run_dir / "update_conflict_round_last.npy", conflict_matrix)
                self._plot_required(distance_matrix, conflict_matrix, novelty, coverage, risks)

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        plot_graph_evolution(self.graph_history, self.run_dir / "figures" / "geometry_graph_evolution.png")
        generate_hypothesis_report(self.run_dir)

    def _select_clients(self, round_id: int) -> list[FederatedClient]:
        fraction = float(get_cfg(self.config, "training.client_fraction", 1.0))
        if fraction >= 1.0:
            return list(self.clients)
        count = max(1, int(round(fraction * len(self.clients))))
        rng = random.Random(int(get_cfg(self.config, "run.seed", 0)) + round_id)
        return rng.sample(self.clients, count)

    def _fedprox_mu(self) -> float:
        configured = float(get_cfg(self.config, "training.fedprox_mu", 0.0))
        if self.method == "fedprox":
            return configured if configured > 0 else float(get_cfg(self.config, "method_defaults.fedprox_mu", 0.01))
        if bool(get_cfg(self.config, "training.apply_fedprox_to_all_methods", False)):
            return configured
        return 0.0

    def _uses_scaffold(self) -> bool:
        return self.base_method == "scaffold"

    def _client_scaffold_control(self, client_id: int) -> dict[str, torch.Tensor] | None:
        if not self._uses_scaffold():
            return None
        return self.scaffold_client_controls.get(int(client_id))

    def _update_scaffold_controls(self, updates: list[ClientUpdate], weights: np.ndarray) -> None:
        if not self._uses_scaffold():
            return
        global_delta: dict[str, torch.Tensor] = {}
        global_counts: dict[str, int] = {}
        valid_updates = [update for update in updates if update.control_delta]
        if not valid_updates:
            return
        participation_scale = float(len(valid_updates)) / max(float(len(self.clients)), 1.0)
        for update in valid_updates:
            if not update.control_delta:
                continue
            client_state = self.scaffold_client_controls.setdefault(
                int(update.client_id),
                _zero_like_state(self.scaffold_global_control),
            )
            for key, delta in update.control_delta.items():
                if key not in self.parameter_state_keys:
                    continue
                delta_cpu = delta.detach().float().cpu()
                client_state[key] = client_state.get(key, torch.zeros_like(delta_cpu)) + delta_cpu
                global_delta[key] = global_delta.get(key, torch.zeros_like(delta_cpu)) + delta_cpu
                global_counts[key] = global_counts.get(key, 0) + 1
        for key, delta in global_delta.items():
            mean_delta = delta / max(float(global_counts.get(key, 1)), 1.0)
            scaled_delta = participation_scale * mean_delta
            self.scaffold_global_control[key] = self.scaffold_global_control.get(key, torch.zeros_like(delta)) + scaled_delta

    def _client_optimizer_overrides(self) -> dict[str, float | None]:
        if not self._uses_scaffold():
            return {}
        return {
            "local_lr": float(get_cfg(self.config, "method_defaults.scaffold_lr", get_cfg(self.config, "training.lr", 0.05))),
            "local_momentum": float(get_cfg(self.config, "method_defaults.scaffold_momentum", 0.0)),
            "local_weight_decay": float(
                get_cfg(
                    self.config,
                    "method_defaults.scaffold_weight_decay",
                    get_cfg(self.config, "training.weight_decay", 0.0),
                )
            ),
        }

    def _fedgeo_cfg(self, name: str, default: Any = None) -> Any:
        method_value = get_cfg(self.config, f"fedgeo.method_overrides.{self.method}.{name}", None)
        if method_value is not None:
            return method_value
        base_method_value = get_cfg(self.config, f"fedgeo.method_overrides.{self.base_method}.{name}", None)
        if base_method_value is not None:
            return base_method_value
        return get_cfg(self.config, f"fedgeo.{name}", default)

    def _uses_fedbn(self) -> bool:
        if not bool(self.bn_state_keys):
            return False
        configured = get_cfg(
            self.config,
            "fedbn.enabled_methods",
            get_cfg(self.config, "training.local_batchnorm_methods", []),
        )
        if isinstance(configured, str):
            configured = [configured]
        configured_methods = {canonical_method_name(str(method)) for method in (configured or [])}
        return (
            self.method == "fedbn"
            or self.method.endswith("_fedbn")
            or self.method in configured_methods
            or self.base_method in configured_methods
        )

    def _client_bn_state(self, client_id: int) -> dict[str, torch.Tensor] | None:
        if not self._uses_fedbn():
            return None
        return self.client_bn_states.get(int(client_id))

    def _store_client_bn_state(self, update: ClientUpdate) -> None:
        if not self._uses_fedbn() or update.state is None:
            return
        self.client_bn_states[int(update.client_id)] = {
            key: value.detach().cpu().clone()
            for key, value in update.state.items()
            if key in self.bn_state_keys
        }

    def _zero_fedbn_delta(self, update: ClientUpdate) -> None:
        """Keep BatchNorm client-local by preventing BN deltas from being aggregated."""
        if not self._uses_fedbn():
            return
        for key in self.bn_state_keys:
            if key in update.delta:
                update.delta[key] = torch.zeros_like(update.delta[key])

    def _activate_client_bn_state(self, client_id: int) -> dict[str, torch.Tensor] | None:
        if not self._uses_fedbn():
            return None
        overrides = self.client_bn_states.get(int(client_id))
        if not overrides:
            return None
        restore = _select_state_keys(self.model.state_dict(), self.bn_state_keys)
        merged = clone_state_dict(self.model.state_dict())
        _merge_state_overrides(merged, overrides)
        self.model.load_state_dict(merged, strict=True)
        return restore

    def _restore_bn_state(self, restore: dict[str, torch.Tensor] | None) -> None:
        if not restore:
            return
        merged = clone_state_dict(self.model.state_dict())
        _merge_state_overrides(merged, restore)
        self.model.load_state_dict(merged, strict=True)

    def _apply_global_update(self, aggregate: Mapping[str, torch.Tensor]) -> None:
        if self.base_method in {"fedopt", "fedadam"}:
            apply_update(self.model, self._server_optimizer_delta(aggregate))
        else:
            apply_update(self.model, aggregate)

    def _server_optimizer_delta(self, aggregate: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        lr = float(get_cfg(self.config, f"method_defaults.{self.base_method}_server_lr", get_cfg(self.config, "method_defaults.fedopt_server_lr", 1.0)))
        if self.base_method == "fedopt":
            momentum = float(get_cfg(self.config, "method_defaults.fedopt_momentum", 0.0))
            if momentum <= 0.0:
                return {key: lr * value.detach().float().cpu() for key, value in aggregate.items()}
            out: dict[str, torch.Tensor] = {}
            for key, value in aggregate.items():
                delta = value.detach().float().cpu()
                prev = self.server_optimizer_m.get(key, torch.zeros_like(delta))
                moment = momentum * prev + delta
                self.server_optimizer_m[key] = moment
                out[key] = lr * moment
            return out

        beta1 = float(get_cfg(self.config, "method_defaults.fedadam_beta1", 0.9))
        beta2 = float(get_cfg(self.config, "method_defaults.fedadam_beta2", 0.99))
        tau = float(get_cfg(self.config, "method_defaults.fedadam_tau", 1e-6))
        self.server_optimizer_step += 1
        out: dict[str, torch.Tensor] = {}
        for key, value in aggregate.items():
            delta = value.detach().float().cpu()
            m_prev = self.server_optimizer_m.get(key, torch.zeros_like(delta))
            v_prev = self.server_optimizer_v.get(key, torch.zeros_like(delta))
            m = beta1 * m_prev + (1.0 - beta1) * delta
            v = beta2 * v_prev + (1.0 - beta2) * (delta ** 2)
            self.server_optimizer_m[key] = m
            self.server_optimizer_v[key] = v
            m_hat = m / max(1.0 - beta1**self.server_optimizer_step, 1e-12)
            v_hat = v / max(1.0 - beta2**self.server_optimizer_step, 1e-12)
            out[key] = lr * m_hat / (torch.sqrt(v_hat) + tau)
        return out

    def _previous_risk_scores(self, selected_clients: list[FederatedClient]) -> np.ndarray | None:
        if self.previous_client_acc is None or self.previous_client_acc.size == 0:
            return None
        risks = client_risk(self.previous_client_acc)
        risk_by_id = {
            client.client_id: float(risks[idx])
            for idx, client in enumerate(self.clients)
            if idx < risks.size
        }
        return np.asarray([risk_by_id.get(client.client_id, 0.0) for client in selected_clients], dtype=float)

    def _label_support_from_previous(self, signatures) -> np.ndarray:
        if self.previous_class_error is None or not signatures:
            return np.zeros(len(signatures), dtype=float)
        return _label_support_risk(signatures, self.previous_class_error)

    @torch.no_grad()
    def _margin_deficit_scores(self, selected_clients: list[FederatedClient]) -> np.ndarray:
        weight = float(self._fedgeo_cfg("risk_control.margin_weight", self._fedgeo_cfg("margin_deficit_weight", 0.0)))
        proto_weight = float(self._fedgeo_cfg("proto_reg_lambda", 0.0))
        if weight <= 0.0 and proto_weight <= 0.0:
            return np.zeros(len(selected_clients), dtype=float)
        threshold = float(self._fedgeo_cfg("margin_threshold", 1.0))
        max_batches = self._fedgeo_cfg("margin_max_batches", None)
        if max_batches is not None:
            max_batches = int(max_batches)
        self.model.to(self.device)
        self.model.eval()
        scores = np.zeros(len(selected_clients), dtype=float)
        for idx, client in enumerate(selected_clients):
            restore = self._activate_client_bn_state(client.client_id)
            try:
                total_loss = 0.0
                total_seen = 0
                for batch_idx, (inputs, targets) in enumerate(client.eval_loader):
                    if max_batches is not None and batch_idx >= max_batches:
                        break
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device).view(-1).long()
                    logits = self.model(inputs)
                    if logits.ndim != 2 or logits.shape[1] <= 1:
                        continue
                    true_logits = logits.gather(1, targets.view(-1, 1)).squeeze(1)
                    masked = logits.clone()
                    masked.scatter_(1, targets.view(-1, 1), float("-inf"))
                    other_logits = masked.max(dim=1).values
                    margin = true_logits - other_logits
                    deficit = torch.relu(torch.as_tensor(threshold, device=self.device) - margin)
                    total_loss += float(deficit.sum().item())
                    total_seen += int(targets.numel())
                scores[idx] = total_loss / max(total_seen, 1)
            finally:
                self._restore_bn_state(restore)
        return scores

    def _risk_control_signal(
        self,
        novelty: np.ndarray | None,
        coverage: np.ndarray | None,
        risk_geo: np.ndarray | None,
        performance_risk: np.ndarray | None,
        label_support_risk: np.ndarray | None,
        margin_deficit: np.ndarray | None,
        conflict_participation: np.ndarray | None,
        label_breadth_risk: np.ndarray | None,
    ) -> np.ndarray | None:
        n = _first_length(
            novelty,
            coverage,
            risk_geo,
            performance_risk,
            label_support_risk,
            margin_deficit,
            conflict_participation,
            label_breadth_risk,
        )
        if n <= 0:
            return None
        signal = np.zeros(n, dtype=float)
        total_weight = 0.0
        components = [
            ("risk_control.novelty_weight", "risk_novelty_weight", novelty, 1.0),
            ("risk_control.coverage_weight", "risk_coverage_weight", coverage, 1.0),
            ("risk_control.risk_geo_weight", "risk_geo_weight", risk_geo, 0.0),
            ("risk_control.previous_risk_weight", "risk_previous_weight", performance_risk, 1.0),
            ("risk_control.label_support_weight", "risk_label_support_weight", label_support_risk, 0.5),
            ("risk_control.margin_weight", "margin_deficit_weight", margin_deficit, 0.0),
            ("risk_control.conflict_weight", "risk_conflict_weight", conflict_participation, 0.5),
            ("risk_control.label_breadth_weight", "risk_label_breadth_weight", label_breadth_risk, 0.25),
        ]
        for nested_name, legacy_name, values, default in components:
            weight = float(self._fedgeo_cfg(nested_name, self._fedgeo_cfg(legacy_name, default)))
            array = _as_length(values, n)
            if weight <= 0.0 or array is None:
                continue
            signal += weight * _normalize(array)
            total_weight += weight
        if total_weight <= 0.0:
            return np.zeros(n, dtype=float)
        return signal / total_weight

    def _geometry_actionability_control(
        self,
        round_id: int,
        distance_matrix: np.ndarray | None,
        conflict_matrix: np.ndarray | None,
    ) -> dict[str, float | str]:
        if not bool(self._fedgeo_cfg("actionability_gate_enabled", False)):
            return {"scale": 1.0, "geo_conflict_corr": 0.0, "mode": "disabled"}
        corr = 0.0
        if (
            distance_matrix is not None
            and conflict_matrix is not None
            and distance_matrix.shape == conflict_matrix.shape
            and distance_matrix.shape[0] > 1
        ):
            corr = pearson_corr(upper_triangle_pairs(distance_matrix), upper_triangle_pairs(conflict_matrix))
        threshold = float(self._fedgeo_cfg("actionability_gate_min_corr", 0.0))
        min_scale = float(np.clip(float(self._fedgeo_cfg("actionability_gate_min_scale", 0.0)), 0.0, 1.0))
        soft_window = max(float(self._fedgeo_cfg("actionability_gate_soft_window", 0.0)), 0.0)
        if corr >= threshold:
            scale = 1.0
            mode = "active"
        elif soft_window > 0.0:
            progress = np.clip((corr - (threshold - soft_window)) / soft_window, 0.0, 1.0)
            scale = min_scale + (1.0 - min_scale) * float(progress)
            mode = "soft_gated"
        else:
            scale = min_scale
            mode = "gated"
        self.geometry_actionability_logger.log(
            {
                **self.log_metadata,
                "round": round_id,
                "geo_conflict_corr": float(corr),
                "threshold": float(threshold),
                "scale": float(scale),
                "mode": mode,
            }
        )
        return {"scale": float(scale), "geo_conflict_corr": float(corr), "mode": mode}

    def _orient_geometry_controls(
        self,
        round_id: int,
        novelty: np.ndarray | None,
        coverage: np.ndarray | None,
        risk_geo: np.ndarray | None,
        performance_risk: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, float | str]]:
        if not bool(self._fedgeo_cfg("orient_geometry_risk_enabled", False)):
            return novelty, coverage, risk_geo, {}
        min_abs_corr = float(self._fedgeo_cfg("orient_geometry_min_abs_corr", 0.05))
        neutralize_weak = bool(self._fedgeo_cfg("orient_geometry_neutralize_weak", True))
        target = _as_length(performance_risk, _first_length(novelty, coverage, risk_geo))
        if target is None or float(np.std(target)) <= 1e-12:
            return novelty, coverage, risk_geo, {
                "novelty_mode": "raw_no_target",
                "coverage_mode": "raw_no_target",
                "risk_geo_mode": "raw_no_target",
            }

        oriented: dict[str, np.ndarray | None] = {}
        info: dict[str, float | str] = {}
        for name, values in [("novelty", novelty), ("coverage", coverage), ("risk_geo", risk_geo)]:
            array = _as_length(values, target.size)
            if array is None:
                oriented[name] = None
                info[f"{name}_mode"] = "missing"
                info[f"{name}_corr"] = 0.0
                continue
            corr = pearson_corr(_normalize(array), _normalize(target))
            info[f"{name}_corr"] = float(corr)
            if corr <= -min_abs_corr:
                oriented[name] = 1.0 - _normalize(array)
                info[f"{name}_mode"] = "inverted"
            elif corr >= min_abs_corr:
                oriented[name] = _normalize(array)
                info[f"{name}_mode"] = "direct"
            elif neutralize_weak:
                oriented[name] = None
                info[f"{name}_mode"] = "neutralized"
            else:
                oriented[name] = array
                info[f"{name}_mode"] = "raw_weak"

        self.geometry_orientation_logger.log(
            {
                **self.log_metadata,
                "round": round_id,
                "novelty_corr": info.get("novelty_corr", 0.0),
                "coverage_corr": info.get("coverage_corr", 0.0),
                "risk_geo_corr": info.get("risk_geo_corr", 0.0),
                "novelty_mode": info.get("novelty_mode", ""),
                "coverage_mode": info.get("coverage_mode", ""),
                "risk_geo_mode": info.get("risk_geo_mode", ""),
            }
        )
        return oriented["novelty"], oriented["coverage"], oriented["risk_geo"], info

    def _build_proto_anchors(self, signatures, graph: np.ndarray | None) -> dict[int, dict[int, torch.Tensor]]:
        if not self._proto_reg_enabled_for_method():
            return {}
        proto_lambda = float(self._fedgeo_cfg("proto_reg_lambda", 0.0))
        if proto_lambda <= 0.0 or not signatures:
            return {}
        if self.base_method == "fedproto":
            return _global_proto_anchors(signatures)
        include_self = bool(self._fedgeo_cfg("proto_reg_include_self", False))
        anchors: dict[int, dict[int, torch.Tensor]] = {}
        n = len(signatures)
        if graph is None or graph.shape != (n, n):
            graph = np.ones((n, n), dtype=float) / max(n, 1)
        for i, signature in enumerate(signatures):
            client_anchors: dict[int, torch.Tensor] = {}
            for cls in range(signature.num_classes):
                if signature.counts.get(cls, 0) <= 0:
                    continue
                parts: list[torch.Tensor] = []
                weights: list[float] = []
                for j, other in enumerate(signatures):
                    if i == j and not include_self:
                        continue
                    if other.counts.get(cls, 0) <= 0:
                        continue
                    prototype = other.prototypes.get(cls)
                    if prototype is None or prototype.numel() == 0:
                        continue
                    weight = float(graph[i, j])
                    if weight <= 0.0:
                        continue
                    parts.append(prototype.detach().float().cpu())
                    weights.append(weight)
                if not parts:
                    continue
                stacked = torch.stack(parts, dim=0)
                weight_tensor = torch.as_tensor(weights, dtype=torch.float32).view(-1, 1)
                anchor = torch.sum(stacked * weight_tensor, dim=0) / torch.clamp(weight_tensor.sum(), min=1e-12)
                client_anchors[cls] = anchor.detach().cpu()
            anchors[signature.client_id] = client_anchors
        return anchors

    def _proto_reg_lambdas(self, risk_control_signal: np.ndarray | None) -> np.ndarray:
        if not self._proto_reg_enabled_for_method():
            n = int(risk_control_signal.size) if risk_control_signal is not None else 0
            return np.zeros(n, dtype=float)
        base_lambda = float(self._fedgeo_cfg("proto_reg_lambda", 0.0))
        n = int(risk_control_signal.size) if risk_control_signal is not None else 0
        if n <= 0:
            return np.empty(0, dtype=float)
        if base_lambda <= 0.0:
            return np.zeros(n, dtype=float)
        risk_scale = float(self._fedgeo_cfg("proto_reg_risk_scale", 0.0))
        if risk_scale <= 0.0:
            return np.full(n, base_lambda, dtype=float)
        return base_lambda * (1.0 + risk_scale * _normalize(risk_control_signal))

    def _proto_reg_enabled_for_method(self) -> bool:
        if self.base_method == "fedproto":
            return True
        methods = self._fedgeo_cfg("proto_reg_methods", ["fedgeo_full"])
        if isinstance(methods, str):
            methods = [methods]
        enabled = {canonical_method_name(str(method)) for method in methods}
        return self.method in enabled or self.base_method in enabled

    def _fedgeo_control(self, round_id: int, rounds: int) -> dict[str, float]:
        """Scale geometry controls without changing the exported geometry protocol."""
        if self.base_method not in {"fedgeo_agg", "fedgeo_fair", "fedgeo_full"}:
            return {
                "scale": 1.0,
                "warmup_scale": 1.0,
                "guard_scale": 1.0,
                "guard_active": 0.0,
                "anchor_alpha": 0.0,
            }

        warmup_rounds = int(get_cfg(self.config, "fedgeo.warmup_rounds", 0))
        warmup_min_scale = float(get_cfg(self.config, "fedgeo.warmup_min_scale", 1.0))
        if warmup_rounds > 0:
            denom = max(float(warmup_rounds), 1.0)
            progress = min(1.0, float(round_id + 1) / denom)
            warmup_scale = warmup_min_scale + (1.0 - warmup_min_scale) * progress
        else:
            warmup_scale = 1.0

        guard_scale = 1.0
        guard_active = 0.0
        if bool(get_cfg(self.config, "fedgeo.guard_enabled", False)) and len(self.eval_history) >= 2:
            before = self.eval_history[-2]
            after = self.eval_history[-1]
            acc_drop = float(before["mean_eval_acc"]) - float(after["mean_eval_acc"])
            risk_improvement = float(before["worst_client_risk"]) - float(after["worst_client_risk"])
            acc_tolerance = float(get_cfg(self.config, "fedgeo.guard_acc_drop_tolerance", 0.01))
            risk_tolerance = float(get_cfg(self.config, "fedgeo.guard_risk_improvement_tolerance", 0.0))
            if acc_drop > acc_tolerance and risk_improvement < risk_tolerance:
                guard_scale = float(get_cfg(self.config, "fedgeo.guard_scale", 0.5))
                guard_active = 1.0

        scale = float(np.clip(warmup_scale * guard_scale, 0.0, 1.0))
        base_anchor = float(self._fedgeo_cfg("anchor_alpha", 0.0))
        anchor_alpha = 1.0 - (1.0 - base_anchor) * scale
        return {
            "scale": scale,
            "warmup_scale": float(warmup_scale),
            "guard_scale": float(guard_scale),
            "guard_active": guard_active,
            "anchor_alpha": float(np.clip(anchor_alpha, 0.0, 1.0)),
        }

    def _communication_config_for_round(self, round_id: int, control: Mapping[str, float]) -> Mapping[str, Any]:
        """Adapt FedGeo-Full's sparse budget while preserving the geometry output protocol."""
        if self.base_method != "fedgeo_full":
            return self.config
        base_fraction = float(get_cfg(self.config, "communication.total_fraction", 1.0))
        target_fraction = base_fraction
        warmup_rounds = int(self._fedgeo_cfg("communication_warmup_rounds", 0))
        if round_id < warmup_rounds:
            target_fraction = max(target_fraction, float(self._fedgeo_cfg("communication_warmup_fraction", base_fraction)))
        if float(control.get("guard_active", 0.0)) > 0.0:
            target_fraction = max(target_fraction, float(self._fedgeo_cfg("communication_guard_fraction", base_fraction)))
        target_fraction = float(np.clip(target_fraction, 0.0, 1.0))
        if abs(target_fraction - base_fraction) <= 1e-12:
            return self.config
        adjusted = copy.deepcopy(dict(self.config))
        communication = adjusted.setdefault("communication", {})
        if isinstance(communication, dict):
            communication["total_fraction"] = target_fraction
        return adjusted

    def _pareto_gate_weights(
        self,
        updates: list[ClientUpdate],
        candidate_weights: np.ndarray,
        round_id: int,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Select the strongest geometry interpolation that is empirically Pareto-safe.

        Alignment guards check whether an update direction is locally sane. This gate
        additionally evaluates candidate aggregates on client eval splits before the
        update is committed, then rejects geometry reweighting that worsens the
        FedAvg-style sparse baseline beyond configured tolerances.
        """
        if self.base_method != "fedgeo_full" or not bool(self._fedgeo_cfg("pareto_gate_enabled", False)):
            return candidate_weights, {}
        if len(updates) <= 1:
            return candidate_weights, {}
        start_round = int(self._fedgeo_cfg("pareto_gate_start_round", 0))
        if round_id < start_round:
            return candidate_weights, {}
        base_weights = sample_weights(updates)
        if candidate_weights.shape != base_weights.shape or float(np.max(np.abs(candidate_weights - base_weights))) <= 1e-12:
            return candidate_weights, {}

        steps = max(int(self._fedgeo_cfg("pareto_gate_steps", 5)), 1)
        betas = np.linspace(0.0, 1.0, steps + 1)
        original_state = clone_state_dict(self.model.state_dict())
        candidates: list[dict[str, float | np.ndarray]] = []
        try:
            for beta in betas:
                weights = (1.0 - float(beta)) * base_weights + float(beta) * candidate_weights
                weights = weights / max(float(np.sum(weights)), 1e-12)
                metrics = self._candidate_update_metrics(updates, weights, original_state)
                score = self._pareto_gate_score(metrics)
                item: dict[str, float | np.ndarray] = {
                    "beta": float(beta),
                    "weights": weights,
                    "score": score,
                    **metrics,
                }
                candidates.append(item)
        finally:
            self.model.load_state_dict(original_state, strict=True)
            self.model.to(self.device)

        if not candidates:
            return candidate_weights, {}

        base = candidates[0]
        mean_tol = float(self._fedgeo_cfg("pareto_gate_mean_tolerance", 0.0))
        worst_tol = float(self._fedgeo_cfg("pareto_gate_worst_acc_tolerance", 0.0))
        risk_tol = float(self._fedgeo_cfg("pareto_gate_worst_risk_tolerance", 0.0))
        min_score_gain = float(self._fedgeo_cfg("pareto_gate_min_score_gain", 0.0))
        feasible = []
        for item in candidates:
            mean_ok = float(item["mean_eval_acc"]) >= float(base["mean_eval_acc"]) - mean_tol
            worst_ok = float(item["worst_client_acc"]) >= float(base["worst_client_acc"]) - worst_tol
            risk_ok = float(item["worst_client_risk"]) <= float(base["worst_client_risk"]) + risk_tol
            if mean_ok and worst_ok and risk_ok:
                feasible.append(item)

        if not feasible:
            selected = base
        else:
            selected = max(feasible, key=lambda item: (float(item["score"]), float(item["beta"])))
            if float(selected["score"]) < float(base["score"]) + min_score_gain:
                selected = base

        for item in candidates:
            self.pareto_gate_logger.log(
                {
                    **self.log_metadata,
                    "round": round_id,
                    "beta": float(item["beta"]),
                    "selected": int(float(item["beta"]) == float(selected["beta"])),
                    "mean_eval_acc": float(item["mean_eval_acc"]),
                    "worst_client_acc": float(item["worst_client_acc"]),
                    "worst_client_risk": float(item["worst_client_risk"]),
                    "score": float(item["score"]),
                    "base_mean_eval_acc": float(base["mean_eval_acc"]),
                    "base_worst_client_acc": float(base["worst_client_acc"]),
                    "base_worst_client_risk": float(base["worst_client_risk"]),
                }
            )

        info = {
            "selected_beta": float(selected["beta"]),
            "selected_score": float(selected["score"]),
            "base_mean_eval_acc": float(base["mean_eval_acc"]),
            "base_worst_acc": float(base["worst_client_acc"]),
            "base_worst_risk": float(base["worst_client_risk"]),
            "selected_mean_eval_acc": float(selected["mean_eval_acc"]),
            "selected_worst_acc": float(selected["worst_client_acc"]),
            "selected_worst_risk": float(selected["worst_client_risk"]),
        }
        return np.asarray(selected["weights"], dtype=float), info

    def _candidate_update_metrics(
        self,
        updates: list[ClientUpdate],
        weights: np.ndarray,
        original_state: Mapping[str, torch.Tensor],
    ) -> dict[str, float]:
        self.model.load_state_dict(original_state, strict=True)
        self.model.to(self.device)
        aggregate = aggregate_sparse(updates, weights) if any(update.mask is not None for update in updates) else aggregate_dense(updates, weights)
        apply_update(self.model, aggregate)
        eval_rows = self._evaluate_clients_unlogged()
        acc = np.asarray([float(row["eval_acc"]) for row in eval_rows], dtype=float)
        risks = client_risk(acc)
        return {
            "mean_eval_acc": float(np.mean(acc)) if acc.size else 0.0,
            "worst_client_acc": float(np.min(acc)) if acc.size else 0.0,
            "worst_client_risk": float(np.max(risks)) if risks.size else 0.0,
        }

    def _evaluate_clients_unlogged(self) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        for client in self.clients:
            restore = self._activate_client_bn_state(client.client_id)
            try:
                metrics = client.evaluate(self.model, self.device)
            finally:
                self._restore_bn_state(restore)
            rows.append({"client_id": client.client_id, **metrics})
        return rows

    def _pareto_gate_score(self, metrics: Mapping[str, float]) -> float:
        mean_weight = float(self._fedgeo_cfg("pareto_gate_mean_weight", 1.0))
        worst_weight = float(self._fedgeo_cfg("pareto_gate_worst_weight", 1.0))
        risk_weight = float(self._fedgeo_cfg("pareto_gate_risk_weight", 1.0))
        return (
            mean_weight * float(metrics.get("mean_eval_acc", 0.0))
            + worst_weight * float(metrics.get("worst_client_acc", 0.0))
            - risk_weight * float(metrics.get("worst_client_risk", 0.0))
        )

    def _compute_geometry(
        self,
        round_id: int,
        selected_clients: list[FederatedClient],
    ):
        if not bool(get_cfg(self.config, "geometry.enabled", True)):
            return None, None, None, None, None, None

        signatures = []
        for client in selected_clients:
            restore = self._activate_client_bn_state(client.client_id)
            try:
                signatures.append(client.compute_signature(self.model, round_id, self.num_classes, self.device))
            finally:
                self._restore_bn_state(restore)
        export_signatures_csv_with_metadata(self.run_dir / "geometry.csv", signatures, metadata=self.log_metadata)
        distance_matrix, _components, _client_ids = compute_distance_matrix(
            signatures,
            weights=get_cfg(self.config, "geometry.distance_weights", None),
        )
        graph = build_geometry_graph(distance_matrix, tau=float(get_cfg(self.config, "geometry.graph_tau", 1.0)))
        export_geometry_graph(self.run_dir / f"geometry_graph_round_{round_id}.npy", graph)
        novelty = compute_novelty_scores(distance_matrix, k=int(get_cfg(self.config, "geometry.novelty_k", 3)))
        coverage = compute_coverage_deficit_scores(
            signatures,
            distance_matrix=distance_matrix,
            graph_weight=float(get_cfg(self.config, "geometry.coverage_graph_weight", 0.75)),
        )
        risk_geo = compute_risk_geometry_scores(
            signatures,
            distance_matrix=distance_matrix,
            coverage_graph_weight=float(get_cfg(self.config, "geometry.risk_coverage_graph_weight", 0.0)),
            label_breadth_weight=float(get_cfg(self.config, "geometry.risk_label_breadth_weight", 0.6)),
            feature_energy_weight=float(get_cfg(self.config, "geometry.risk_feature_energy_weight", 0.0)),
        )
        feature_energy = compute_feature_energy_deficit_scores(signatures)
        export_round_geometry_outputs(
            output_dir=self.run_dir / "geometry_outputs",
            round_id=round_id,
            signatures=signatures,
            distance_matrix=distance_matrix,
            geometry_graph=graph,
            novelty_scores=novelty,
            coverage_deficit_scores=coverage,
            risk_geo_scores=risk_geo,
            label_breadth_scores=_label_complexity_scores(signatures),
            feature_energy_deficit_scores=feature_energy,
            metadata=self.log_metadata,
        )
        self.graph_history.append(graph_summary(graph, round_id))
        return signatures, distance_matrix, graph, novelty, coverage, risk_geo

    def _evaluate_clients(self, round_id: int) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        eval_every = int(get_cfg(self.config, "training.eval_every", 1))
        if eval_every <= 0 or round_id % eval_every != 0:
            return rows
        for client in self.clients:
            restore = self._activate_client_bn_state(client.client_id)
            try:
                metrics = client.evaluate(self.model, self.device)
            finally:
                self._restore_bn_state(restore)
            rows.append({"client_id": client.client_id, **metrics})
        return rows

    def _evaluate_global_class_error(self) -> np.ndarray:
        correct = np.zeros(self.num_classes, dtype=float)
        total = np.zeros(self.num_classes, dtype=float)
        for client in self.clients:
            restore = self._activate_client_bn_state(client.client_id)
            try:
                client_correct, client_total = client.evaluate_class_counts(self.model, self.device, self.num_classes)
            finally:
                self._restore_bn_state(restore)
            correct += client_correct
            total += client_total
        class_acc = np.divide(correct, total, out=np.zeros_like(correct), where=total > 0)
        return 1.0 - class_acc

    def _export_fedrisk_artifacts(self, round_id: int) -> None:
        export_fedrisk_model_outputs(
            run_dir=self.run_dir,
            round_id=round_id,
            model=self.model,
            clients=self.clients,
            config=self.config,
            device=self.device,
            num_classes=self.num_classes,
            client_state_overrides=self.client_bn_states if self._uses_fedbn() else None,
        )

    def _log_round_metrics(
        self,
        round_id: int,
        updates: list[ClientUpdate],
        signatures,
        distance_matrix,
        graph,
        novelty,
        coverage,
        risk_geo,
        cosine_matrix: np.ndarray,
        conflict_matrix: np.ndarray,
        drift: np.ndarray,
        eval_rows: list[dict[str, float]],
        drops: np.ndarray,
        risks: np.ndarray,
        label_support_risks: np.ndarray,
        label_complexity: np.ndarray,
        all_risks: np.ndarray,
    ) -> None:
        train_loss = np.asarray([update.train_metrics["train_loss"] for update in updates], dtype=float)
        train_acc = np.asarray([update.train_metrics["train_acc"] for update in updates], dtype=float)
        eval_acc = np.asarray([row["eval_acc"] for row in eval_rows], dtype=float) if eval_rows else np.empty(0)

        geo_conflict_corr = 0.0
        geo_risk_corr = 0.0
        geo_label_support_risk_corr = 0.0
        geo_risk_partial_label_complexity_corr = 0.0
        mean_geo_distance = None
        if distance_matrix is not None:
            geo_conflict_corr = pearson_corr(upper_triangle_pairs(distance_matrix), upper_triangle_pairs(conflict_matrix))
            mean_geo_distance = _mean_distance_per_client(distance_matrix)
            if risks.size == mean_geo_distance.size:
                geo_risk_corr = pearson_corr(mean_geo_distance, risks)
            if label_support_risks.size == mean_geo_distance.size:
                geo_label_support_risk_corr = pearson_corr(mean_geo_distance, label_support_risks)
            if risks.size == mean_geo_distance.size and label_complexity.size == mean_geo_distance.size:
                geo_risk_partial_label_complexity_corr = partial_corr(mean_geo_distance, risks, label_complexity)
        coverage_label_support_risk_corr = (
            pearson_corr(coverage, label_support_risks)
            if coverage is not None and label_support_risks.size == coverage.size
            else 0.0
        )
        risk_geo_client_risk_corr = (
            pearson_corr(risk_geo, risks) if risk_geo is not None and risks.size == risk_geo.size else 0.0
        )
        coverage_risk_partial_label_complexity_corr = (
            partial_corr(coverage, risks, label_complexity)
            if coverage is not None and risks.size == coverage.size and label_complexity.size == coverage.size
            else 0.0
        )

        self.metrics_logger.log(
            {
                "round": round_id,
                **self.log_metadata,
                "mean_train_loss": float(np.mean(train_loss)),
                "mean_train_acc": float(np.mean(train_acc)),
                "mean_eval_acc": float(np.mean(eval_acc)) if eval_acc.size else 0.0,
                "worst_client_acc": float(np.min(eval_acc)) if eval_acc.size else 0.0,
                "worst_client_risk": float(np.max(all_risks)) if all_risks.size else 0.0,
                "mean_accuracy_drop": float(np.mean(drops)) if drops.size else 0.0,
                "mean_drift_norm": float(np.mean(drift)) if drift.size else 0.0,
                "max_drift_norm": float(np.max(drift)) if drift.size else 0.0,
                "mean_update_conflict": _mean_offdiag(conflict_matrix),
                "mean_update_cosine": _mean_offdiag(cosine_matrix),
                "geo_update_conflict_corr": geo_conflict_corr,
                "geo_client_risk_corr": geo_risk_corr,
                "geo_label_support_risk_corr": geo_label_support_risk_corr,
                "coverage_label_support_risk_corr": coverage_label_support_risk_corr,
                "risk_geo_score_client_risk_corr": risk_geo_client_risk_corr,
                "geo_risk_partial_label_complexity_corr": geo_risk_partial_label_complexity_corr,
                "coverage_risk_partial_label_complexity_corr": coverage_risk_partial_label_complexity_corr,
                "mean_geometry_novelty": float(np.mean(novelty)) if novelty is not None else 0.0,
                "mean_coverage_deficit": float(np.mean(coverage)) if coverage is not None else 0.0,
                "mean_label_support_risk": float(np.mean(label_support_risks)) if label_support_risks.size else 0.0,
                "mean_label_complexity": float(np.mean(label_complexity)) if label_complexity.size else 0.0,
                "mean_risk_geo_score": float(np.mean(risk_geo)) if risk_geo is not None else 0.0,
            }
        )

        per_client_path = self.run_dir / "per_client_metrics.csv"
        fieldnames = [
            "method",
            "seed",
            "dataset",
            "heterogeneity",
            "round",
            "client_id",
            "train_loss",
            "train_acc",
            "eval_acc",
            "accuracy_drop",
            "client_risk",
            "label_support_risk",
            "label_complexity",
            "drift_norm",
            "mean_geo_distance",
            "geometry_novelty",
            "coverage_deficit",
            "risk_geo_score",
        ]
        exists = per_client_path.exists()
        with per_client_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            update_by_id = {update.client_id: update for update in updates}
            train_by_id = {update.client_id: update.train_metrics for update in updates}
            drift_by_id = {update.client_id: float(drift[idx]) for idx, update in enumerate(updates)}
            selected_ids = [update.client_id for update in updates]
            novelty_by_id = _array_by_client_id(selected_ids, novelty)
            coverage_by_id = _array_by_client_id(selected_ids, coverage)
            risk_geo_by_id = _array_by_client_id(selected_ids, risk_geo)
            mean_geo_by_id = _array_by_client_id(selected_ids, mean_geo_distance)
            drop_by_id = _array_by_client_id(selected_ids, drops)
            risk_by_id = _array_by_client_id(selected_ids, risks)
            label_support_risk_by_id = _array_by_client_id(selected_ids, label_support_risks)
            label_complexity_by_id = _array_by_client_id(selected_ids, label_complexity)
            rows = eval_rows if eval_rows else [{"client_id": update.client_id, "eval_acc": 0.0} for update in updates]
            for eval_row in rows:
                client_id = int(eval_row["client_id"])
                train_metrics = train_by_id.get(client_id, {})
                writer.writerow(
                    {
                        "round": round_id,
                        **self.log_metadata,
                        "client_id": client_id,
                        "train_loss": train_metrics.get("train_loss", ""),
                        "train_acc": train_metrics.get("train_acc", ""),
                        "eval_acc": eval_row.get("eval_acc", 0.0),
                        "accuracy_drop": drop_by_id.get(client_id, ""),
                        "client_risk": risk_by_id.get(client_id, ""),
                        "label_support_risk": label_support_risk_by_id.get(client_id, ""),
                        "label_complexity": label_complexity_by_id.get(client_id, ""),
                        "drift_norm": drift_by_id.get(client_id, ""),
                        "mean_geo_distance": mean_geo_by_id.get(client_id, ""),
                        "geometry_novelty": novelty_by_id.get(client_id, ""),
                        "coverage_deficit": coverage_by_id.get(client_id, ""),
                        "risk_geo_score": risk_geo_by_id.get(client_id, ""),
                    }
                )

    def _save_round_diagnostics(
        self,
        round_id: int,
        updates: list[ClientUpdate],
        distance_matrix,
        cosine_matrix: np.ndarray,
        conflict_matrix: np.ndarray,
        drift: np.ndarray,
        novelty,
        coverage,
        risk_geo,
        risks: np.ndarray,
        label_support_risks: np.ndarray,
        label_complexity: np.ndarray,
    ) -> None:
        if not bool(get_cfg(self.config, "diagnostics.enabled", True)):
            return

        diagnostics_dir = self.run_dir / "diagnostics"
        save_matrix(diagnostics_dir / f"update_cosine_round_{round_id}.npy", cosine_matrix)
        save_matrix(diagnostics_dir / f"update_conflict_round_{round_id}.npy", conflict_matrix)
        if distance_matrix is not None:
            save_matrix(diagnostics_dir / f"d_geo_round_{round_id}.npy", distance_matrix)

        mean_geo_distance = _mean_distance_per_client(distance_matrix) if distance_matrix is not None else None
        geo_conflict_corr = (
            pearson_corr(upper_triangle_pairs(distance_matrix), upper_triangle_pairs(conflict_matrix))
            if distance_matrix is not None
            else 0.0
        )
        geo_risk_corr = (
            pearson_corr(mean_geo_distance, risks)
            if mean_geo_distance is not None and risks.size == mean_geo_distance.size
            else 0.0
        )
        coverage_risk_corr = (
            pearson_corr(coverage, risks) if coverage is not None and risks.size == coverage.size else 0.0
        )
        geo_label_support_risk_corr = (
            pearson_corr(mean_geo_distance, label_support_risks)
            if mean_geo_distance is not None and label_support_risks.size == mean_geo_distance.size
            else 0.0
        )
        coverage_label_support_risk_corr = (
            pearson_corr(coverage, label_support_risks)
            if coverage is not None and label_support_risks.size == coverage.size
            else 0.0
        )
        risk_geo_client_risk_corr = (
            pearson_corr(risk_geo, risks) if risk_geo is not None and risks.size == risk_geo.size else 0.0
        )
        geo_risk_partial_label_complexity_corr = (
            partial_corr(mean_geo_distance, risks, label_complexity)
            if mean_geo_distance is not None
            and risks.size == mean_geo_distance.size
            and label_complexity.size == mean_geo_distance.size
            else 0.0
        )
        coverage_risk_partial_label_complexity_corr = (
            partial_corr(coverage, risks, label_complexity)
            if coverage is not None and risks.size == coverage.size and label_complexity.size == coverage.size
            else 0.0
        )
        self.diagnostics_logger.log(
            {
                **self.log_metadata,
                "round": round_id,
                "mean_update_cosine": _mean_offdiag(cosine_matrix),
                "mean_update_conflict": _mean_offdiag(conflict_matrix),
                "geo_update_conflict_corr": geo_conflict_corr,
                "geo_client_risk_corr": geo_risk_corr,
                "coverage_client_risk_corr": coverage_risk_corr,
                "geo_label_support_risk_corr": geo_label_support_risk_corr,
                "coverage_label_support_risk_corr": coverage_label_support_risk_corr,
                "risk_geo_score_client_risk_corr": risk_geo_client_risk_corr,
                "geo_risk_partial_label_complexity_corr": geo_risk_partial_label_complexity_corr,
                "coverage_risk_partial_label_complexity_corr": coverage_risk_partial_label_complexity_corr,
                "mean_drift_norm": float(np.mean(drift)) if drift.size else 0.0,
                "mean_geometry_novelty": float(np.mean(novelty)) if novelty is not None else 0.0,
                "mean_coverage_deficit": float(np.mean(coverage)) if coverage is not None else 0.0,
                "mean_label_support_risk": float(np.mean(label_support_risks)) if label_support_risks.size else 0.0,
                "mean_label_complexity": float(np.mean(label_complexity)) if label_complexity.size else 0.0,
                "mean_risk_geo_score": float(np.mean(risk_geo)) if risk_geo is not None else 0.0,
            }
        )

        if distance_matrix is not None:
            self._write_pairwise_diagnostics(round_id, updates, distance_matrix, cosine_matrix, conflict_matrix)

    def _write_pairwise_diagnostics(
        self,
        round_id: int,
        updates: list[ClientUpdate],
        distance_matrix: np.ndarray,
        cosine_matrix: np.ndarray,
        conflict_matrix: np.ndarray,
    ) -> None:
        path = self.run_dir / "diagnostics" / f"pairwise_diagnostics_round_{round_id}.csv"
        fieldnames = [
            "method",
            "seed",
            "dataset",
            "heterogeneity",
            "round",
            "client_i",
            "client_j",
            "d_geo",
            "update_cosine",
            "update_conflict",
        ]
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            for i in range(len(updates)):
                for j in range(i + 1, len(updates)):
                    writer.writerow(
                        {
                            **self.log_metadata,
                            "round": round_id,
                            "client_i": updates[i].client_id,
                            "client_j": updates[j].client_id,
                            "d_geo": float(distance_matrix[i, j]),
                            "update_cosine": float(cosine_matrix[i, j]),
                            "update_conflict": float(conflict_matrix[i, j]),
                        }
                    )

    def _plot_required(self, distance_matrix, conflict_matrix, novelty, coverage, risks) -> None:
        fig_dir = self.run_dir / "figures"
        if distance_matrix is not None:
            plot_heatmap(distance_matrix, "Geometry Distance", fig_dir / "geo_distance_heatmap.png")
            plot_scatter(
                upper_triangle_pairs(distance_matrix),
                upper_triangle_pairs(conflict_matrix),
                "d_geo",
                "Update conflict",
                "Geometry Distance vs Update Conflict",
                fig_dir / "geo_distance_vs_update_conflict.png",
            )
            if novelty is not None and risks.size == novelty.size:
                plot_scatter(
                    _mean_distance_per_client(distance_matrix),
                    risks,
                    "Mean d_geo to other clients",
                    "Client risk",
                    "Geometry Distance vs Client Risk",
                    fig_dir / "geo_distance_vs_client_risk.png",
                )
        plot_heatmap(conflict_matrix, "Update Conflict", fig_dir / "update_conflict_heatmap.png", cmap="magma")
        if coverage is not None and risks.size == coverage.size:
            plot_scatter(
                coverage,
                risks,
                "Coverage deficit",
                "Client risk",
                "Coverage Deficit vs Worst Risk",
                fig_dir / "coverage_deficit_vs_worst_risk.png",
            )


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _batchnorm_state_keys(model: torch.nn.Module) -> set[str]:
    prefixes: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            prefixes.append(f"{name}." if name else "")
    if not prefixes:
        return set()
    keys: set[str] = set()
    for key in model.state_dict().keys():
        if any(key.startswith(prefix) for prefix in prefixes):
            keys.add(key)
    return keys


def _select_state_keys(state: Mapping[str, torch.Tensor], keys: set[str]) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in state.items() if key in keys}


def _zero_parameter_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: torch.zeros_like(param.detach().float().cpu()) for name, param in model.named_parameters()}


def _zero_like_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: torch.zeros_like(value.detach().float().cpu()) for key, value in state.items()}


def _merge_state_overrides(
    state: dict[str, torch.Tensor] | Mapping[str, torch.Tensor],
    overrides: Mapping[str, torch.Tensor],
) -> None:
    for key, value in overrides.items():
        if key not in state:
            continue
        target = state[key]
        state[key] = value.detach().clone().to(device=target.device, dtype=target.dtype)


def _global_proto_anchors(signatures) -> dict[int, dict[int, torch.Tensor]]:
    """FedProto-style count-weighted global class prototypes for every client."""
    if not signatures:
        return {}
    global_anchors: dict[int, torch.Tensor] = {}
    num_classes = int(signatures[0].num_classes)
    for cls in range(num_classes):
        parts: list[torch.Tensor] = []
        weights: list[float] = []
        for signature in signatures:
            count = int(signature.counts.get(cls, 0))
            prototype = signature.prototypes.get(cls)
            if count <= 0 or prototype is None or prototype.numel() == 0:
                continue
            parts.append(prototype.detach().float().cpu())
            weights.append(float(count))
        if not parts:
            continue
        stacked = torch.stack(parts, dim=0)
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32).view(-1, 1)
        global_anchors[cls] = (
            torch.sum(stacked * weight_tensor, dim=0) / torch.clamp(weight_tensor.sum(), min=1e-12)
        ).detach().cpu()
    return {signature.client_id: dict(global_anchors) for signature in signatures}


def _normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    if values.size == 0:
        return values
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    if max_val - min_val < 1e-12:
        return np.zeros_like(values)
    return (values - min_val) / (max_val - min_val)


def _first_length(*arrays) -> int:
    for values in arrays:
        if values is None:
            continue
        array = np.asarray(values, dtype=float)
        if array.size:
            return int(array.size)
    return 0


def _as_length(values, length: int) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if array.size != length:
        return None
    return array


def _mean_offdiag(matrix: np.ndarray) -> float:
    if matrix.shape[0] <= 1:
        return 0.0
    return float(np.mean(matrix[~np.eye(matrix.shape[0], dtype=bool)]))


def _mean_offdiag_per_client(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=float)
    if matrix.shape[0] == 1:
        return np.zeros(1, dtype=float)
    masked = matrix.astype(float).copy()
    np.fill_diagonal(masked, np.nan)
    return np.nanmean(masked, axis=1)


def _mean_distance_per_client(matrix: np.ndarray | None) -> np.ndarray:
    if matrix is None or matrix.shape[0] == 0:
        return np.empty(0, dtype=float)
    if matrix.shape[0] == 1:
        return np.zeros(1, dtype=float)
    masked = matrix.astype(float).copy()
    np.fill_diagonal(masked, np.nan)
    return np.nanmean(masked, axis=1)


def _label_support_risk(signatures, class_error: np.ndarray) -> np.ndarray:
    if not signatures or class_error.size == 0:
        return np.empty(0, dtype=float)
    risks = np.zeros(len(signatures), dtype=float)
    for idx, signature in enumerate(signatures):
        hist = signature.label_histogram.detach().cpu().numpy().astype(float)
        if hist.sum() <= 0:
            continue
        weights = hist / hist.sum()
        risks[idx] = float(np.dot(weights, class_error[: hist.size]))
    return risks


def _label_complexity_scores(signatures) -> np.ndarray:
    """How broad a client's label support is, normalized to [0, 1]."""
    if not signatures:
        return np.empty(0, dtype=float)
    scores = np.zeros(len(signatures), dtype=float)
    for idx, signature in enumerate(signatures):
        hist = signature.label_histogram.detach().cpu().numpy().astype(float)
        if hist.size == 0:
            continue
        scores[idx] = float(np.mean(hist > 0))
    return scores


def _array_by_client_id(client_ids: list[int], values) -> dict[int, float]:
    if values is None:
        return {}
    values = np.asarray(values, dtype=float)
    return {client_id: float(values[idx]) for idx, client_id in enumerate(client_ids) if idx < len(values)}


def _select_client_values(client_ids: list[int], eval_rows: list[dict[str, float]], values: np.ndarray) -> np.ndarray:
    if not eval_rows or values.size == 0:
        return np.zeros(len(client_ids), dtype=float)
    by_id = {int(row["client_id"]): float(values[idx]) for idx, row in enumerate(eval_rows) if idx < len(values)}
    return np.asarray([by_id.get(client_id, 0.0) for client_id in client_ids], dtype=float)


def _heterogeneity_setting(config: Mapping[str, Any]) -> str:
    partition = str(get_cfg(config, "data.partition", "domain"))
    if partition == "label_skew_dirichlet":
        return f"{partition}:alpha={get_cfg(config, 'data.dirichlet_alpha', 'na')}"
    dataset = str(get_cfg(config, "data.dataset", "unknown"))
    domains = get_cfg(config, "data.domains", None)
    if domains:
        return f"{dataset}:domains={','.join(str(domain) for domain in domains)}"
    return partition
