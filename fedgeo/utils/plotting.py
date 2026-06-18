"""Plotting utilities for FedGeo diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_heatmap(matrix: np.ndarray, title: str, path: str | Path, cmap: str = "viridis") -> None:
    plt = _setup()
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Client")
    ax.set_ylabel("Client")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_scatter(
    x: Iterable[float],
    y: Iterable[float],
    xlabel: str,
    ylabel: str,
    title: str,
    path: str | Path,
) -> None:
    plt = _setup()
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x_arr, y_arr, s=28, alpha=0.8)
    if x_arr.size >= 2 and np.std(x_arr) > 0 and np.std(y_arr) > 0:
        slope, intercept = np.polyfit(x_arr, y_arr, deg=1)
        xs = np.linspace(float(np.min(x_arr)), float(np.max(x_arr)), 100)
        ax.plot(xs, slope * xs + intercept, color="black", linewidth=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_graph_evolution(history: list[dict[str, float]], path: str | Path) -> None:
    plt = _setup()
    rounds = [row["round"] for row in history]
    mean_affinity = [row.get("mean_offdiag_affinity", 0.0) for row in history]
    entropy = [row.get("mean_row_entropy", 0.0) for row in history]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(rounds, mean_affinity, marker="o", label="Mean off-diagonal affinity")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Affinity")
    ax2 = ax1.twinx()
    ax2.plot(rounds, entropy, marker="s", color="tab:orange", label="Mean row entropy")
    ax2.set_ylabel("Entropy")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    ax1.set_title("Geometry Graph Evolution")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
