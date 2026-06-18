"""Aggregation rules for dense and sparse client updates."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping

import numpy as np
import torch

from fedgeo.fl.communication import base_method_name, canonical_method_name
from fedgeo.fl.state import ClientUpdate
from fedgeo.geometry.novelty import normalize_scores
from fedgeo.utils.params import flatten_state_dict, unflatten_to_state_dict


def sample_weights(updates: list[ClientUpdate]) -> np.ndarray:
    counts = np.asarray([update.num_samples for update in updates], dtype=float)
    total = float(np.sum(counts))
    if total <= 0:
        return np.ones(len(updates), dtype=float) / max(len(updates), 1)
    return counts / total


def loss_reweighted_weights(updates: list[ClientUpdate], q: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """q-FFL-style baseline weights using client training losses only."""
    base_weights = sample_weights(updates)
    losses = np.asarray([float(update.train_metrics.get("train_loss", 0.0)) for update in updates], dtype=float)
    losses = np.maximum(losses, float(eps))
    q = max(float(q), 0.0)
    weights = base_weights * np.power(losses, q)
    total = float(np.sum(weights))
    if total <= 0:
        return base_weights
    return weights / total


def afl_style_weights(
    updates: list[ClientUpdate],
    performance_risk: np.ndarray | None = None,
    gamma: float = 1.0,
) -> np.ndarray:
    """Agnostic/fair FL-style baseline weights without visual geometry."""
    base_weights = sample_weights(updates)
    if performance_risk is not None:
        signal = normalize_scores(performance_risk)
    else:
        losses = np.asarray([float(update.train_metrics.get("train_loss", 0.0)) for update in updates], dtype=float)
        signal = normalize_scores(losses)
    weights = base_weights * (1.0 + max(float(gamma), 0.0) * signal)
    total = float(np.sum(weights))
    if total <= 0:
        return base_weights
    return weights / total


def fedgeo_weights(
    updates: list[ClientUpdate],
    method: str,
    novelty: np.ndarray | None,
    coverage_deficit: np.ndarray | None,
    graph: np.ndarray | None,
    risk_geo_score: np.ndarray | None = None,
    performance_risk: np.ndarray | None = None,
    risk_control_signal: np.ndarray | None = None,
    agg_gamma: float = 1.0,
    fair_gamma: float = 1.0,
    fair_coverage_weight: float = 1.0,
    fair_risk_geo_weight: float = 0.0,
    fair_novelty_weight: float = 0.0,
    performance_risk_weight: float = 0.0,
    max_weight_ratio: float | None = None,
    max_client_weight: float | None = None,
    anchor_alpha: float = 0.0,
    qffl_q: float = 1.0,
    guarded_dro_rho: float = 0.0,
    risk_floor_min_ratio: float | None = None,
    risk_floor_quantile: float = 0.75,
    alignment_guard_enabled: bool = False,
    alignment_guard_epsilon: float = 0.0,
    alignment_guard_quantile: float = 0.75,
    alignment_guard_steps: int = 8,
    alignment_guard_mean_min_cosine: float | None = None,
    alignment_guard_tail_min_cosine: float | None = None,
    alignment_guard_mean_progress_ratio: float | None = None,
) -> np.ndarray:
    """Compute client aggregation weights for FedAvg/FedGeo variants."""
    base_weights = sample_weights(updates)
    weights = base_weights.copy()
    method = canonical_method_name(method)
    base_method = base_method_name(method)
    if base_method == "qffl":
        return loss_reweighted_weights(updates, q=qffl_q)
    if base_method == "afl":
        return afl_style_weights(updates, performance_risk=performance_risk, gamma=fair_gamma)
    if base_method in {
        "fedavg",
        "fedprox",
        "fedbn",
        "fedproto",
        "scaffold",
        "fedopt",
        "fedadam",
        "topk",
        "random_k",
        "utility_only",
        "fedgeo_diag",
        "fedgeo_comm",
    }:
        return weights

    multiplier = np.ones_like(weights)
    if base_method in {"fedgeo_agg", "fedgeo_full"} and novelty is not None:
        centrality = None
        if graph is not None and graph.size:
            centrality = np.mean(graph, axis=0)
            centrality = normalize_scores(centrality)
        novelty_norm = normalize_scores(novelty)
        if centrality is None:
            multiplier *= np.exp(-agg_gamma * novelty_norm)
        else:
            multiplier *= np.exp(agg_gamma * (centrality - novelty_norm))

    if base_method in {"fedgeo_fair", "fedgeo_full"}:
        fair_signal = np.zeros_like(weights)
        signal_mass = 0.0
        if coverage_deficit is not None and fair_coverage_weight > 0:
            fair_signal += float(fair_coverage_weight) * normalize_scores(coverage_deficit)
            signal_mass += float(fair_coverage_weight)
        if risk_geo_score is not None and fair_risk_geo_weight > 0:
            fair_signal += float(fair_risk_geo_weight) * normalize_scores(risk_geo_score)
            signal_mass += float(fair_risk_geo_weight)
        if signal_mass <= 0.0 and coverage_deficit is not None:
            fair_signal += normalize_scores(coverage_deficit)
        if novelty is not None and fair_novelty_weight > 0:
            fair_signal += float(fair_novelty_weight) * normalize_scores(novelty)
        if performance_risk is not None and performance_risk_weight > 0:
            fair_signal += float(performance_risk_weight) * normalize_scores(performance_risk)
        fair_signal = normalize_scores(fair_signal)
        multiplier *= 1.0 + fair_gamma * fair_signal

    weights = weights * multiplier
    if base_method == "fedgeo_full" and risk_control_signal is not None and guarded_dro_rho > 0:
        risk_signal = normalize_scores(np.asarray(risk_control_signal, dtype=float))
        if risk_signal.size == weights.size:
            weights = weights * np.exp(float(guarded_dro_rho) * risk_signal)
    if (
        base_method == "fedgeo_full"
        and risk_control_signal is not None
        and risk_floor_min_ratio is not None
        and float(risk_floor_min_ratio) > 0
    ):
        risk_signal = normalize_scores(np.asarray(risk_control_signal, dtype=float))
        if risk_signal.size == weights.size:
            threshold = float(np.quantile(risk_signal, float(np.clip(risk_floor_quantile, 0.0, 1.0))))
            high_risk = risk_signal >= threshold
            if bool(np.any(high_risk)):
                floor = base_weights * float(risk_floor_min_ratio)
                weights[high_risk] = np.maximum(weights[high_risk], floor[high_risk])
    if max_weight_ratio is not None and max_weight_ratio > 0:
        weights = np.minimum(weights, base_weights * float(max_weight_ratio))
    if max_client_weight is not None and max_client_weight > 0:
        weights = np.minimum(weights, float(max_client_weight))
    total = float(np.sum(weights))
    if total <= 0:
        return np.ones_like(weights) / max(len(weights), 1)
    weights = weights / total

    anchor_alpha = float(np.clip(anchor_alpha, 0.0, 1.0))
    if anchor_alpha > 0.0:
        weights = anchor_alpha * base_weights + (1.0 - anchor_alpha) * weights
        weights = weights / max(float(np.sum(weights)), 1e-12)
    if base_method == "fedgeo_full" and alignment_guard_enabled:
        weights = _alignment_guard_weights(
            updates=updates,
            base_weights=base_weights,
            candidate_weights=weights,
            risk_control_signal=risk_control_signal,
            epsilon=alignment_guard_epsilon,
            high_risk_quantile=alignment_guard_quantile,
            steps=alignment_guard_steps,
            mean_min_cosine=alignment_guard_mean_min_cosine,
            tail_min_cosine=alignment_guard_tail_min_cosine,
            mean_progress_ratio=alignment_guard_mean_progress_ratio,
        )
    return weights


def aggregate_dense(updates: list[ClientUpdate], weights: np.ndarray) -> OrderedDict[str, torch.Tensor]:
    if not updates:
        raise ValueError("No updates to aggregate.")
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in updates[0].delta.keys():
        acc = torch.zeros_like(updates[0].delta[key].detach().float().cpu())
        for weight, update in zip(weights, updates):
            acc = acc + float(weight) * update.delta[key].detach().float().cpu()
        out[key] = acc.to(dtype=updates[0].delta[key].dtype)
    return out


def aggregate_sparse(updates: list[ClientUpdate], weights: np.ndarray) -> OrderedDict[str, torch.Tensor]:
    if not updates:
        raise ValueError("No updates to aggregate.")
    if all(update.mask is None for update in updates):
        return aggregate_dense(updates, weights)

    flat_updates = []
    masks = []
    metadata = None
    for update in updates:
        flat, meta = flatten_state_dict(update.delta)
        metadata = meta
        flat_updates.append(flat)
        masks.append(torch.ones_like(flat, dtype=torch.bool) if update.mask is None else update.mask.cpu().bool())

    stacked = torch.stack(flat_updates, dim=0).float()
    mask_tensor = torch.stack(masks, dim=0).float()
    weight_tensor = torch.as_tensor(weights, dtype=torch.float32).view(-1, 1)
    numerator = torch.sum(stacked * mask_tensor * weight_tensor, dim=0)
    denominator = torch.sum(mask_tensor * weight_tensor, dim=0)
    aggregated_flat = torch.where(denominator > 0, numerator / torch.clamp(denominator, min=1e-12), torch.zeros_like(numerator))
    assert metadata is not None
    return unflatten_to_state_dict(aggregated_flat, metadata)


def apply_update(model: torch.nn.Module, aggregated_delta: Mapping[str, torch.Tensor]) -> None:
    state = model.state_dict()
    new_state = OrderedDict()
    for key, value in state.items():
        if key in aggregated_delta and torch.is_floating_point(value):
            new_state[key] = value.detach().cpu() + aggregated_delta[key].detach().cpu().to(dtype=value.dtype)
        else:
            new_state[key] = value.detach().cpu().clone()
    model.load_state_dict(new_state, strict=True)


def _alignment_guard_weights(
    updates: list[ClientUpdate],
    base_weights: np.ndarray,
    candidate_weights: np.ndarray,
    risk_control_signal: np.ndarray | None,
    epsilon: float,
    high_risk_quantile: float,
    steps: int,
    mean_min_cosine: float | None = None,
    tail_min_cosine: float | None = None,
    mean_progress_ratio: float | None = None,
) -> np.ndarray:
    if len(updates) <= 1:
        return candidate_weights
    flat_updates = [flatten_state_dict(update.delta)[0].float() for update in updates]
    if any(flat.numel() == 0 for flat in flat_updates):
        return candidate_weights
    stacked = torch.stack(flat_updates, dim=0)
    masks = []
    for update, flat in zip(updates, flat_updates):
        if update.mask is None:
            masks.append(torch.ones_like(flat, dtype=torch.bool))
        else:
            masks.append(update.mask.cpu().bool())
    mask_tensor = torch.stack(masks, dim=0)
    risk = np.asarray(risk_control_signal, dtype=float) if risk_control_signal is not None else np.ones(len(updates))
    if risk.size != len(updates):
        risk = np.ones(len(updates), dtype=float)
    threshold = float(np.quantile(risk, float(np.clip(high_risk_quantile, 0.0, 1.0))))
    high_risk = risk >= threshold
    if not bool(np.any(high_risk)):
        high_risk = np.ones(len(updates), dtype=bool)
    base_aggregate = _effective_aggregate_flat(stacked, mask_tensor, base_weights)
    steps = max(int(steps), 1)
    for alpha in np.linspace(1.0, 0.0, steps + 1):
        weights = (1.0 - alpha) * base_weights + alpha * candidate_weights
        weights = weights / max(float(np.sum(weights)), 1e-12)
        aggregate = _effective_aggregate_flat(stacked, mask_tensor, weights)
        if _alignment_is_safe(
            stacked_updates=stacked,
            aggregate=aggregate,
            high_risk=high_risk,
            epsilon=float(epsilon),
            base_aggregate=base_aggregate,
            mean_min_cosine=mean_min_cosine,
            tail_min_cosine=tail_min_cosine,
            mean_progress_ratio=mean_progress_ratio,
        ):
            return weights
    return base_weights


def _effective_aggregate_flat(
    stacked_updates: torch.Tensor,
    mask_tensor: torch.Tensor,
    weights: np.ndarray,
) -> torch.Tensor:
    weight_tensor = torch.as_tensor(weights, dtype=torch.float32).view(-1, 1)
    mask_float = mask_tensor.float()
    numerator = torch.sum(stacked_updates * mask_float * weight_tensor, dim=0)
    denominator = torch.sum(mask_float * weight_tensor, dim=0)
    return torch.where(denominator > 0, numerator / torch.clamp(denominator, min=1e-12), torch.zeros_like(numerator))


def _alignment_is_safe(
    stacked_updates: torch.Tensor,
    aggregate: torch.Tensor,
    high_risk: np.ndarray,
    epsilon: float,
    base_aggregate: torch.Tensor | None = None,
    mean_min_cosine: float | None = None,
    tail_min_cosine: float | None = None,
    mean_progress_ratio: float | None = None,
) -> bool:
    aggregate_norm = torch.linalg.norm(aggregate)
    if float(aggregate_norm.item()) <= 1e-12:
        return True
    if mean_min_cosine is not None:
        base_norm = torch.linalg.norm(base_aggregate) if base_aggregate is not None else torch.tensor(0.0)
        if float(base_norm.item()) > 1e-12:
            progress = torch.dot(aggregate, base_aggregate)
            if mean_progress_ratio is not None:
                required = float(mean_progress_ratio) * float((base_norm**2).item())
                if float(progress.item()) < required:
                    return False
            base_cosine = progress / torch.clamp(aggregate_norm * base_norm, min=1e-12)
            if float(base_cosine.item()) < float(mean_min_cosine):
                return False
    selected = torch.as_tensor(high_risk, dtype=torch.bool)
    client_updates = stacked_updates[selected]
    if client_updates.numel() == 0:
        return True
    client_norms = torch.linalg.norm(client_updates, dim=1)
    denom = torch.clamp(client_norms * aggregate_norm, min=1e-12)
    cosines = torch.matmul(client_updates, aggregate) / denom
    min_tail = float(tail_min_cosine) if tail_min_cosine is not None else -float(epsilon)
    return bool(torch.all(cosines >= min_tail).item())
