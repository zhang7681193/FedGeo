"""Reusable visual distribution geometry API."""

from .distances import compute_distance_matrix, pair_signature_distance
from .export import (
    export_geometry_graph,
    export_round_geometry_outputs,
    export_signatures_csv,
    export_signatures_csv_with_metadata,
    load_round_geometry_outputs,
)
from .graph import build_geometry_graph, graph_summary
from .novelty import (
    compute_coverage_deficit_scores,
    compute_feature_energy_deficit_scores,
    compute_label_breadth_scores,
    compute_novelty_scores,
    compute_risk_geometry_scores,
)
from .signature import ClientVisualSignature, compute_client_visual_signature

__all__ = [
    "ClientVisualSignature",
    "compute_client_visual_signature",
    "pair_signature_distance",
    "compute_distance_matrix",
    "build_geometry_graph",
    "graph_summary",
    "compute_novelty_scores",
    "compute_coverage_deficit_scores",
    "compute_feature_energy_deficit_scores",
    "compute_label_breadth_scores",
    "compute_risk_geometry_scores",
    "export_signatures_csv",
    "export_geometry_graph",
    "export_round_geometry_outputs",
    "export_signatures_csv_with_metadata",
    "load_round_geometry_outputs",
]
