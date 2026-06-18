"""Diagnostics for update conflict, risk, and geometry relationships."""

from .metrics import (
    accuracy_drop,
    client_risk,
    drift_norms,
    pearson_corr,
    update_conflict_matrix,
    update_cosine_matrix,
)
from .hypothesis import generate_hypothesis_report

__all__ = [
    "update_cosine_matrix",
    "update_conflict_matrix",
    "drift_norms",
    "accuracy_drop",
    "client_risk",
    "pearson_corr",
    "generate_hypothesis_report",
]
