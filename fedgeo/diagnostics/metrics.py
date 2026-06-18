"""Diagnostic metrics for FL rounds."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from fedgeo.utils.params import flatten_state_dict, state_l2_norm


def update_cosine_matrix(updates: list[Mapping[str, torch.Tensor]]) -> np.ndarray:
    flats = [flatten_state_dict(update)[0] for update in updates]
    n = len(flats)
    matrix = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            left = flats[i]
            right = flats[j]
            denom = torch.linalg.norm(left) * torch.linalg.norm(right)
            cosine = 0.0 if float(denom.item()) == 0.0 else float(torch.dot(left, right).item() / denom.item())
            matrix[i, j] = cosine
            matrix[j, i] = cosine
    return matrix


def update_conflict_matrix(updates: list[Mapping[str, torch.Tensor]]) -> np.ndarray:
    """Return pairwise conflict in [0, 1], with 1 meaning opposite updates."""
    cosine = update_cosine_matrix(updates)
    return np.clip((1.0 - cosine) / 2.0, 0.0, 1.0)


def drift_norms(updates: list[Mapping[str, torch.Tensor]]) -> np.ndarray:
    return np.asarray([state_l2_norm(update) for update in updates], dtype=float)


def accuracy_drop(previous_acc: np.ndarray | None, current_acc: np.ndarray) -> np.ndarray:
    if previous_acc is None:
        return np.zeros_like(current_acc, dtype=float)
    return previous_acc.astype(float) - current_acc.astype(float)


def client_risk(client_acc: np.ndarray) -> np.ndarray:
    """Worst-client risk proxy: gap below mean client accuracy."""
    mean_acc = float(np.mean(client_acc)) if client_acc.size else 0.0
    return np.maximum(mean_acc - client_acc.astype(float), 0.0)


def pearson_corr(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(float).reshape(-1)
    right = right.astype(float).reshape(-1)
    mask = np.isfinite(left) & np.isfinite(right)
    left = left[mask]
    right = right[mask]
    if left.size < 2 or float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def partial_corr(left: np.ndarray, right: np.ndarray, covariates: np.ndarray) -> float:
    """Pearson correlation after linearly residualizing one or more covariates."""
    left = left.astype(float).reshape(-1)
    right = right.astype(float).reshape(-1)
    covariates = np.asarray(covariates, dtype=float)
    if covariates.ndim == 1:
        covariates = covariates.reshape(-1, 1)
    mask = np.isfinite(left) & np.isfinite(right) & np.all(np.isfinite(covariates), axis=1)
    left = left[mask]
    right = right[mask]
    covariates = covariates[mask]
    if left.size < covariates.shape[1] + 3:
        return 0.0
    return pearson_corr(_residualize(left, covariates), _residualize(right, covariates))


def _residualize(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(values.shape[0]), covariates])
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    return values - design @ coefficients
