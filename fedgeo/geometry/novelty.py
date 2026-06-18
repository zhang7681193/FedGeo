"""Novelty and coverage deficit scores."""

from __future__ import annotations

import numpy as np

from fedgeo.geometry.signature import ClientVisualSignature


def compute_novelty_scores(distance_matrix: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean distance to the k nearest other clients."""
    n = distance_matrix.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=float)
    k = max(1, min(k, n - 1))
    scores = np.zeros(n, dtype=float)
    for i in range(n):
        row = np.delete(distance_matrix[i], i)
        scores[i] = float(np.mean(np.sort(row)[:k]))
    return scores


def compute_coverage_deficit_scores(
    signatures: list[ClientVisualSignature],
    distance_matrix: np.ndarray | None = None,
    graph_weight: float = 0.75,
) -> np.ndarray:
    """Score clients carrying under-covered or fragile visual modes.

    The score is high when a client carries modes that are rare across clients,
    have low local support, high feature uncertainty/radius, or isolated
    same-class prototypes. This is intentionally more visual than a plain label
    histogram score because minority-domain underperformance is rarely explained
    by labels alone.
    """
    if not signatures:
        return np.empty(0, dtype=float)
    hists = np.stack(
        [signature.label_histogram.detach().cpu().numpy().astype(float) for signature in signatures],
        axis=0,
    )
    arrays = [signature.as_arrays() for signature in signatures]
    global_hist = np.sum(hists, axis=0)
    presence = hists > 0
    class_presence = np.mean(presence, axis=0)
    presence_deficit = 1.0 - class_presence
    sample_deficit = _normalize_vector(1.0 / np.sqrt(global_hist + 1.0))
    class_undercoverage = 0.7 * presence_deficit + 0.3 * sample_deficit

    count_deficit = _local_count_deficit(hists)
    uncertainty = _client_class_values(arrays, "uncertainties")
    radii = _client_class_values(arrays, "radii")
    uncertainty_deficit = _normalize_present_values(uncertainty, presence)
    radius_deficit = _normalize_present_values(radii, presence)
    prototype_isolation = _class_prototype_isolation(arrays, presence)

    signature_scores = np.zeros(len(signatures), dtype=float)
    for i, hist in enumerate(hists):
        total = float(hist.sum())
        if total <= 0:
            signature_scores[i] = 0.0
            continue
        local_dist = hist / total
        rare_mass = float(np.dot(local_dist, class_undercoverage))
        scarcity_mass = float(np.dot(local_dist, count_deficit[i]))
        visual_fragility = float(
            np.dot(
                local_dist,
                0.35 * uncertainty_deficit[i]
                + 0.25 * radius_deficit[i]
                + 0.40 * prototype_isolation[i],
            )
        )
        narrowness = _entropy_deficit(local_dist)
        missing_fraction = float(np.mean(hist == 0))
        signature_scores[i] = (
            rare_mass
            + 0.75 * visual_fragility
            + 0.50 * scarcity_mass
            + 0.25 * narrowness
            + 0.15 * missing_fraction
        )
    signature_scores = normalize_scores(signature_scores)

    if distance_matrix is None:
        return signature_scores

    graph_coverage_deficit = _graph_coverage_deficit(distance_matrix)
    graph_weight = float(np.clip(graph_weight, 0.0, 1.0))
    return normalize_scores((1.0 - graph_weight) * signature_scores + graph_weight * graph_coverage_deficit)


def compute_label_breadth_scores(signatures: list[ClientVisualSignature]) -> np.ndarray:
    """Fraction of classes present in each client's label support."""
    if not signatures:
        return np.empty(0, dtype=float)
    scores = np.zeros(len(signatures), dtype=float)
    for idx, signature in enumerate(signatures):
        hist = signature.label_histogram.detach().cpu().numpy().astype(float)
        scores[idx] = float(np.mean(hist > 0)) if hist.size else 0.0
    return scores


def compute_feature_energy_deficit_scores(signatures: list[ClientVisualSignature]) -> np.ndarray:
    """Score clients whose class prototypes have low visual feature energy."""
    if not signatures:
        return np.empty(0, dtype=float)
    scores = np.zeros(len(signatures), dtype=float)
    for idx, signature in enumerate(signatures):
        norms = []
        for cls, count in signature.counts.items():
            if count <= 0:
                continue
            prototype = signature.prototypes.get(cls)
            if prototype is not None:
                norms.append(float(prototype.detach().cpu().float().norm().item()))
        scores[idx] = float(np.mean(norms)) if norms else 0.0
    return normalize_scores(np.max(scores) - scores) if scores.size else scores


def compute_risk_geometry_scores(
    signatures: list[ClientVisualSignature],
    distance_matrix: np.ndarray | None = None,
    coverage_graph_weight: float = 0.0,
    label_breadth_weight: float = 0.6,
    feature_energy_weight: float = 0.0,
) -> np.ndarray:
    """Risk-oriented geometry score for label-skew settings.

    Pairwise graph isolation is useful for update conflict, but in label skew it
    can invert local risk because narrow-label clients can be easier. This score
    combines client label-support breadth with no/low-graph coverage deficit.
    For pretrained domain features, low prototype energy can also indicate a
    hard non-natural visual domain such as sketch or quickdraw.
    """
    if not signatures:
        return np.empty(0, dtype=float)
    label_breadth_weight = float(max(label_breadth_weight, 0.0))
    feature_energy_weight = float(max(feature_energy_weight, 0.0))
    coverage_weight = max(1.0 - label_breadth_weight - feature_energy_weight, 0.0)
    breadth = normalize_scores(compute_label_breadth_scores(signatures))
    coverage = compute_coverage_deficit_scores(
        signatures,
        distance_matrix=distance_matrix,
        graph_weight=coverage_graph_weight,
    )
    energy_deficit = compute_feature_energy_deficit_scores(signatures)
    total_weight = label_breadth_weight + coverage_weight + feature_energy_weight
    if total_weight <= 0:
        return np.zeros(len(signatures), dtype=float)
    score = (
        label_breadth_weight * breadth
        + coverage_weight * coverage
        + feature_energy_weight * energy_deficit
    ) / total_weight
    return normalize_scores(score)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(float)
    if scores.size == 0:
        return scores
    min_val = float(np.min(scores))
    max_val = float(np.max(scores))
    if max_val - min_val < 1e-12:
        return np.zeros_like(scores)
    return (scores - min_val) / (max_val - min_val)


def _normalize_vector(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    min_val = float(np.min(values)) if values.size else 0.0
    max_val = float(np.max(values)) if values.size else 0.0
    if max_val - min_val < 1e-12:
        return np.zeros_like(values)
    return (values - min_val) / (max_val - min_val)


def _local_count_deficit(hists: np.ndarray) -> np.ndarray:
    deficit = np.zeros_like(hists, dtype=float)
    present = hists > 0
    deficit[present] = 1.0 / np.sqrt(hists[present] + 1.0)
    return _normalize_present_values(deficit, present)


def _client_class_values(arrays: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    if not arrays:
        return np.empty((0, 0), dtype=float)
    return np.stack([array[key].astype(float) for array in arrays], axis=0)


def _normalize_present_values(values: np.ndarray, present: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=float)
    if not bool(present.any()):
        return out
    finite_values = values[present]
    min_val = float(np.min(finite_values))
    max_val = float(np.max(finite_values))
    if max_val - min_val < 1e-12:
        return out
    out[present] = (values[present] - min_val) / (max_val - min_val)
    return out


def _class_prototype_isolation(arrays: list[dict[str, np.ndarray]], present: np.ndarray) -> np.ndarray:
    if not arrays:
        return np.empty((0, 0), dtype=float)
    prototypes = np.stack([array["prototypes"].astype(float) for array in arrays], axis=0)
    n, num_classes = present.shape
    isolation = np.zeros((n, num_classes), dtype=float)
    for cls in range(num_classes):
        present_clients = np.flatnonzero(present[:, cls])
        if len(present_clients) <= 1:
            isolation[present_clients, cls] = 1.0
            continue
        class_prototypes = prototypes[present_clients, cls, :]
        for local_idx, client_idx in enumerate(present_clients):
            others = np.delete(class_prototypes, local_idx, axis=0)
            distances = np.linalg.norm(others - prototypes[client_idx, cls, :], axis=1)
            isolation[client_idx, cls] = float(np.mean(distances))
    return _normalize_present_values(isolation, present)


def _entropy_deficit(local_dist: np.ndarray) -> float:
    present = local_dist > 0
    if int(np.sum(present)) <= 1:
        return 1.0
    entropy = -float(np.sum(local_dist[present] * np.log(local_dist[present])))
    max_entropy = float(np.log(len(local_dist)))
    if max_entropy <= 0:
        return 0.0
    return float(np.clip(1.0 - entropy / max_entropy, 0.0, 1.0))


def _graph_coverage_deficit(distance_matrix: np.ndarray) -> np.ndarray:
    if distance_matrix.shape[0] == 0:
        return np.empty(0, dtype=float)
    if distance_matrix.shape[0] == 1:
        return np.zeros(1, dtype=float)
    masked = distance_matrix.astype(float).copy()
    np.fill_diagonal(masked, np.nan)
    mean_distance = np.nanmean(masked, axis=1)
    return normalize_scores(mean_distance)
