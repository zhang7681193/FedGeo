"""Sparse communication rules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from fedgeo.config import get_cfg
from fedgeo.fl.state import ClientUpdate
from fedgeo.utils.params import flatten_state_dict


SPARSE_METHODS = {"random_k", "topk", "utility_only", "fedgeo_comm", "fedgeo_full"}
GEOMETRY_BUDGET_METHODS = {"fedgeo_comm", "fedgeo_full"}


def canonical_method_name(method: str) -> str:
    return method.lower().replace("-", "_")


def base_method_name(method: str) -> str:
    method = canonical_method_name(method)
    if method != "fedbn" and method.endswith("_fedbn"):
        return method[: -len("_fedbn")]
    return method


def layer_privacy_risk_vector(
    delta: Mapping[str, torch.Tensor],
    risk_config: Mapping[str, float],
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    default = float(risk_config.get("default", 0.0))
    for name, tensor in delta.items():
        if not torch.is_floating_point(tensor):
            continue
        risk = default
        lowered = name.lower()
        for pattern, value in risk_config.items():
            if pattern == "default":
                continue
            if pattern.lower() in lowered:
                risk = float(value)
                break
        parts.append(torch.full((tensor.numel(),), risk, dtype=torch.float32))
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)


def allocate_budgets(
    difficulty: np.ndarray,
    total_fraction: float,
    min_fraction: float,
    eta: float,
) -> np.ndarray:
    """Allocate per-client coordinate fractions from geometry difficulty."""
    n = len(difficulty)
    if n == 0:
        return np.empty(0, dtype=float)
    total_mass = max(float(total_fraction), 0.0) * n
    min_mass = min(max(float(min_fraction), 0.0), 1.0) * n
    remaining = max(total_mass - min_mass, 0.0)
    logits = eta * difficulty.astype(float)
    logits = logits - np.max(logits)
    probs = np.exp(logits) / max(float(np.sum(np.exp(logits))), 1e-12)
    budgets = float(min_fraction) + remaining * probs
    return np.clip(budgets, 0.0, 1.0)


def sparsify_updates(
    updates: list[ClientUpdate],
    method: str,
    config: Mapping[str, Any],
    difficulty: np.ndarray | None,
    previous_global_delta: Mapping[str, torch.Tensor] | None = None,
) -> list[dict[str, float]]:
    """Attach coordinate masks to updates and return communication rows."""
    method = canonical_method_name(method)
    base_method = base_method_name(method)
    active_epsilon = float(get_cfg(config, "communication.active_epsilon", 1e-12))
    if base_method not in SPARSE_METHODS:
        rows = []
        for update in updates:
            update.mask = None
            update.communication_fraction = 1.0
            flat, _ = flatten_state_dict(update.delta)
            total = int(flat.numel())
            active = _active_coordinate_stats(flat, None, active_epsilon)
            update.communication_coordinates = total
            rows.append(
                {
                    "client_id": update.client_id,
                    "budget_fraction": 1.0,
                    "budget_basis": "all",
                    "budget_coordinate_count": total,
                    "sent_coordinates": update.communication_coordinates,
                    "total_coordinates": total,
                    **active,
                    "difficulty": 0.0,
                }
            )
        return rows

    if difficulty is None:
        difficulty = np.zeros(len(updates), dtype=float)
    total_fraction = float(get_cfg(config, "communication.total_fraction", 0.1))
    min_fraction = float(get_cfg(config, "communication.min_fraction", 0.02))
    budget_basis = str(get_cfg(config, "communication.budget_basis", "all")).lower()
    eta = float(get_cfg(config, "communication.eta", 3.0))
    if base_method in GEOMETRY_BUDGET_METHODS:
        budgets = allocate_budgets(difficulty, total_fraction, min_fraction, eta)
        uniform_blend = float(get_cfg(config, "communication.geometry_budget_uniform_blend", 0.0))
        uniform_blend = float(np.clip(uniform_blend, 0.0, 1.0))
        if uniform_blend > 0.0:
            budgets = (1.0 - uniform_blend) * budgets + uniform_blend * float(total_fraction)
    else:
        budgets = np.full(len(updates), float(total_fraction), dtype=float)

    prev_flat = None
    if previous_global_delta is not None:
        prev_flat, _ = flatten_state_dict(previous_global_delta)

    rng = torch.Generator()
    rng.manual_seed(int(get_cfg(config, "run.seed", 0)) + 10_000)

    rows: list[dict[str, float]] = []
    for idx, update in enumerate(updates):
        flat, _ = flatten_state_dict(update.delta)
        total = int(flat.numel())
        active_mask = _active_mask(flat, active_epsilon)
        protected_mask = _protected_coordinate_mask(update.delta, method, config, active_mask)
        budget_total = int(active_mask.sum().item()) if budget_basis == "active" else total
        k = max(1, int(round(float(budgets[idx]) * budget_total))) if budget_total else 0
        if total == 0:
            mask = torch.empty(0, dtype=torch.bool)
        else:
            utility_mode = str(get_cfg(config, "communication.utility_mode", "abs_delta"))
            if base_method == "utility_only":
                utility_mode = str(get_cfg(config, "communication.utility_only_mode", utility_mode))
            elif base_method in GEOMETRY_BUDGET_METHODS:
                utility_mode = str(get_cfg(config, "communication.geometry_utility_mode", utility_mode))
            scores = _coordinate_scores(
                flat=flat,
                method=base_method,
                previous_flat=prev_flat,
                difficulty=float(difficulty[idx]),
                risk=layer_privacy_risk_vector(
                    update.delta,
                    get_cfg(config, "communication.layer_privacy_risk", {"default": 0.0}),
                ),
                utility_mode=utility_mode,
                mu=float(get_cfg(config, "communication.mu", 0.1)),
                lambda_privacy=float(get_cfg(config, "communication.lambda_privacy", 0.0)),
                rng=rng,
            )
            if budget_basis == "active":
                scores = torch.where(active_mask, scores, torch.full_like(scores, float("-inf")))
            topk = torch.topk(scores, k=min(k, total), largest=True).indices
            mask = torch.zeros(total, dtype=torch.bool)
            mask[topk] = True
            if protected_mask.numel() == mask.numel() and torch.any(protected_mask):
                mask = torch.logical_or(mask, protected_mask)
        update.mask = mask
        update.communication_fraction = float(mask.float().mean().item()) if total else 0.0
        update.communication_coordinates = int(mask.sum().item())
        active = _active_coordinate_stats(flat, mask, active_epsilon)
        rows.append(
            {
                "client_id": update.client_id,
                "budget_fraction": float(budgets[idx]),
                "budget_basis": budget_basis,
                "budget_coordinate_count": budget_total,
                "sent_coordinates": update.communication_coordinates,
                "total_coordinates": total,
                "protected_coordinates": int(protected_mask.sum().item()) if protected_mask.numel() else 0,
                **active,
                "difficulty": float(difficulty[idx]),
            }
        )
    return rows


def _active_coordinate_stats(flat: torch.Tensor, mask: torch.Tensor | None, epsilon: float) -> dict[str, float]:
    """Measure whether a sparse budget covers the coordinates that actually changed."""
    total = int(flat.numel())
    if total == 0:
        return {
            "active_coordinates": 0,
            "active_sent_coordinates": 0,
            "active_fraction": 0.0,
            "active_coverage_fraction": 0.0,
            "sent_to_active_ratio": 0.0,
        }
    active_mask = _active_mask(flat, epsilon)
    if mask is None:
        sent_mask = torch.ones(total, dtype=torch.bool)
    else:
        sent_mask = mask.detach().cpu().bool()
    active_count = int(active_mask.sum().item())
    active_sent = int(torch.logical_and(active_mask, sent_mask).sum().item())
    sent_count = int(sent_mask.sum().item())
    return {
        "active_coordinates": active_count,
        "active_sent_coordinates": active_sent,
        "active_fraction": float(active_count / total),
        "active_coverage_fraction": float(active_sent / active_count) if active_count else 0.0,
        "sent_to_active_ratio": float(sent_count / active_count) if active_count else 0.0,
    }


def _active_mask(flat: torch.Tensor, epsilon: float) -> torch.Tensor:
    return torch.abs(flat.detach().float().cpu()) > float(epsilon)


def _protected_coordinate_mask(
    delta: Mapping[str, torch.Tensor],
    method: str,
    config: Mapping[str, Any],
    active_mask: torch.Tensor,
) -> torch.Tensor:
    patterns = _protected_layer_patterns(method, config)
    if not patterns:
        return torch.zeros_like(active_mask, dtype=torch.bool)
    parts: list[torch.Tensor] = []
    for name, tensor in delta.items():
        if not torch.is_floating_point(tensor):
            continue
        lowered = name.lower()
        protect = any(pattern in lowered for pattern in patterns)
        parts.append(torch.full((tensor.numel(),), protect, dtype=torch.bool))
    if not parts:
        return torch.zeros_like(active_mask, dtype=torch.bool)
    mask = torch.cat(parts)
    if mask.numel() != active_mask.numel():
        return torch.zeros_like(active_mask, dtype=torch.bool)
    if bool(get_cfg(config, "communication.protect_active_only", True)):
        mask = torch.logical_and(mask, active_mask)
    return mask


def _protected_layer_patterns(method: str, config: Mapping[str, Any]) -> list[str]:
    base_method = base_method_name(method)
    protected = get_cfg(config, "communication.protected_layers", None)
    patterns: Any
    if isinstance(protected, Mapping):
        patterns = protected.get(method, protected.get(base_method, protected.get("default", [])))
    else:
        patterns = protected or []
    if isinstance(patterns, str):
        patterns = [patterns]
    return [str(pattern).lower() for pattern in patterns if str(pattern)]


def _coordinate_scores(
    flat: torch.Tensor,
    method: str,
    previous_flat: torch.Tensor | None,
    difficulty: float,
    risk: torch.Tensor,
    utility_mode: str,
    mu: float,
    lambda_privacy: float,
    rng: torch.Generator,
) -> torch.Tensor:
    if method == "random_k":
        return torch.rand(flat.shape, generator=rng)
    if method == "topk":
        return torch.abs(flat)
    if (
        utility_mode == "signed_alignment"
        and previous_flat is not None
        and previous_flat.numel() == flat.numel()
        and torch.max(torch.abs(previous_flat.cpu())) > 0
    ):
        utility = flat * previous_flat.cpu()
    else:
        utility = torch.abs(flat)
    if method == "utility_only":
        return utility
    if risk.numel() != flat.numel():
        risk = torch.zeros_like(flat)
    return utility + float(mu) * float(difficulty) - float(lambda_privacy) * risk
