"""Geometry graph construction."""

from __future__ import annotations

import numpy as np


def build_geometry_graph(distance_matrix: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Build row-normalized geometry affinity graph.

    A_ij = exp(-d_geo(i,j)/tau) / sum_k exp(-d_geo(i,k)/tau)
    """
    if tau <= 0:
        raise ValueError("tau must be positive.")
    logits = -distance_matrix.astype(float) / tau
    logits = logits - np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    denom = np.sum(weights, axis=1, keepdims=True)
    return weights / np.maximum(denom, 1e-12)


def graph_summary(graph: np.ndarray, round_id: int) -> dict[str, float]:
    n = graph.shape[0]
    if n <= 1:
        mean_offdiag = 0.0
    else:
        offdiag = graph[~np.eye(n, dtype=bool)]
        mean_offdiag = float(np.mean(offdiag))
    entropy = -np.sum(graph * np.log(np.maximum(graph, 1e-12)), axis=1)
    return {
        "round": float(round_id),
        "mean_offdiag_affinity": mean_offdiag,
        "mean_row_entropy": float(np.mean(entropy)),
    }
