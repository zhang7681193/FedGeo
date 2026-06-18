"""Distances between client visual signatures."""

from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from fedgeo.geometry.signature import ClientVisualSignature


DEFAULT_DISTANCE_WEIGHTS = {
    "proto": 1.0,
    "cov": 0.2,
    "radius": 0.2,
    "uncertainty": 0.2,
    "label": 0.5,
    "missing": 1.0,
}


def _mean_l2(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return 0.0
    return float(np.mean(np.linalg.norm(left - right, axis=1)))


def _safe_distribution(hist: np.ndarray) -> np.ndarray:
    hist = hist.astype(float)
    total = float(hist.sum())
    if total <= 0:
        return np.ones_like(hist, dtype=float) / max(len(hist), 1)
    return hist / total


def _js_divergence(left_hist: np.ndarray, right_hist: np.ndarray, eps: float = 1e-12) -> float:
    p = _safe_distribution(left_hist) + eps
    q = _safe_distribution(right_hist) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def pair_signature_distance(
    left: ClientVisualSignature,
    right: ClientVisualSignature,
    weights: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Return component distances and weighted `d_geo` for two signatures."""
    weights = dict(DEFAULT_DISTANCE_WEIGHTS if weights is None else weights)
    left_present = left.present_mask()
    right_present = right.present_mask()
    common = left_present & right_present
    missing = left_present ^ right_present
    left_arrays = left.as_arrays()
    right_arrays = right.as_arrays()

    d_proto = _mean_l2(left_arrays["prototypes"][common], right_arrays["prototypes"][common])
    d_cov = _mean_l2(
        np.sqrt(left_arrays["variances"][common] + 1e-12),
        np.sqrt(right_arrays["variances"][common] + 1e-12),
    )
    d_radius = (
        float(np.mean(np.abs(left_arrays["radii"][common] - right_arrays["radii"][common])))
        if bool(common.any())
        else 0.0
    )
    d_uncertainty = (
        float(np.mean(np.abs(left_arrays["uncertainties"][common] - right_arrays["uncertainties"][common])))
        if bool(common.any())
        else 0.0
    )
    d_label = _js_divergence(left_arrays["label_histogram"], right_arrays["label_histogram"])
    d_missing = float(missing.sum() / max(len(missing), 1))

    d_geo = (
        weights.get("proto", 0.0) * d_proto
        + weights.get("cov", 0.0) * d_cov
        + weights.get("radius", 0.0) * d_radius
        + weights.get("uncertainty", 0.0) * d_uncertainty
        + weights.get("label", 0.0) * d_label
        + weights.get("missing", 0.0) * d_missing
    )
    return {
        "d_proto": d_proto,
        "d_cov": d_cov,
        "d_radius": d_radius,
        "d_uncertainty": d_uncertainty,
        "d_label": d_label,
        "d_missing": d_missing,
        "d_geo": float(d_geo),
    }


def compute_distance_matrix(
    signatures: list[ClientVisualSignature],
    weights: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[int]]:
    """Compute an NxN matrix of `d_geo` and per-component matrices."""
    n = len(signatures)
    client_ids = [signature.client_id for signature in signatures]
    components: dict[str, np.ndarray] = {
        key: np.zeros((n, n), dtype=np.float64)
        for key in ["d_proto", "d_cov", "d_radius", "d_uncertainty", "d_label", "d_missing", "d_geo"]
    }
    for i in range(n):
        for j in range(i + 1, n):
            distances = pair_signature_distance(signatures[i], signatures[j], weights=weights)
            for key, value in distances.items():
                components[key][i, j] = value
                components[key][j, i] = value
    return components["d_geo"].copy(), components, client_ids


def upper_triangle_pairs(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[0] < 2:
        return np.empty(0, dtype=float)
    idx = np.triu_indices(matrix.shape[0], k=1)
    return matrix[idx].astype(float)
