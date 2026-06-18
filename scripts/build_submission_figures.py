"""Generate polished paper figures from the final experiment matrix."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


OUT = Path("paper/pami_submission/figures")
MATRIX = Path("paper/pami_submission/tables/final_experiment_matrix.csv")


DISPLAY = {
    "PACS|core stability check": "PACS core\nFedGeo-Full",
    "PACS|primary FedGeo training-control result": "PACS full table\nFedGeo-Full",
    "PACS|sparse compatibility with strong local-normalization baseline": "PACS+FedBN\nsparse frontier",
    "OfficeCaltech|additional real-domain support": "OfficeCaltech\nFedGeo-Comm",
    "OfficeHome|lossless sparse FedBN compatibility": "OfficeHome\nFedBN-Comm",
    "DomainNetMini|conditional geometry-actionability support": "DomainNetMini\ngated FedBN",
    "BloodMNIST|medical label-skew application": "BloodMNIST\nfloor-sparse",
    "CIFAR-100|large-class appendix boundary": "CIFAR-100\nboundary",
    "CIFAR-10|label-skew tradeoff boundary": "CIFAR-10\nboundary",
    "PACS-CLIP|VFM feature-space training-control support": "PACS-CLIP\nhead control",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MATRIX)
    df = df[df["delta_worst_risk"].notna()].copy()
    for col in ["delta_mean_acc", "delta_worst_acc", "delta_worst_risk", "delta_conflict", "active_coverage"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["label"] = df.apply(_label, axis=1)
    # Use the 10-seed PACS row in overview plots, while keeping the five-seed full-baseline row in tables.
    plot_df = df[~((df["dataset"] == "PACS") & (df["best_use"] == "primary FedGeo training-control result"))].copy()
    _worst_risk(plot_df)
    _tradeoff(plot_df)
    _comm_vs_risk(plot_df)


def _label(row: pd.Series) -> str:
    return DISPLAY.get(f"{row['dataset']}|{row['best_use']}", f"{row['dataset']}\n{row['fedgeo_method']}")


def _color(row: pd.Series) -> str:
    tier = str(row["tier"])
    if tier == "main":
        return "#1f77b4"
    if tier in {"support", "application", "diagnostic-control"}:
        return "#2ca02c"
    if tier == "boundary":
        return "#7f7f7f"
    return "#9467bd"


def _worst_risk(df: pd.DataFrame) -> None:
    data = df.sort_values("delta_worst_risk", ascending=True).reset_index(drop=True)
    fig_h = max(5.2, 0.55 * len(data) + 1.2)
    fig, ax = plt.subplots(figsize=(10.8, fig_h), dpi=220)
    colors = [_color(row) for _, row in data.iterrows()]
    bars = ax.barh(data["label"], data["delta_worst_risk"], color=colors, edgecolor="white", linewidth=0.7)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("Delta worst-client risk vs reference (lower is better)", fontsize=11)
    ax.set_title("FedGeo Worst-Client Risk Control Across Settings", fontsize=13, pad=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=9)
    xmin = min(data["delta_worst_risk"].min() - 0.012, -0.012)
    xmax = max(data["delta_worst_risk"].max() + 0.012, 0.012)
    ax.set_xlim(xmin, xmax)
    for bar, value in zip(bars, data["delta_worst_risk"]):
        x = value - 0.004 if value < 0 else value + 0.004
        ha = "right" if value < 0 else "left"
        ax.text(x, bar.get_y() + bar.get_height() / 2, f"{value:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "final_worst_risk_delta.png", bbox_inches="tight")
    plt.close(fig)


def _tradeoff(df: pd.DataFrame) -> None:
    data = df[df["delta_mean_acc"].notna()].copy()
    fig, ax = plt.subplots(figsize=(9.6, 6.2), dpi=220)
    for _, row in data.iterrows():
        ax.scatter(row["delta_mean_acc"], row["delta_worst_risk"], s=90, color=_color(row), edgecolor="white", linewidth=0.8)
        xoff = -8 if row["delta_mean_acc"] > 0.035 else 6
        ha = "right" if row["delta_mean_acc"] > 0.035 else "left"
        ax.annotate(
            row["label"].replace("\n", " "),
            (row["delta_mean_acc"], row["delta_worst_risk"]),
            xytext=(xoff, 5),
            textcoords="offset points",
            fontsize=8,
            ha=ha,
        )
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Delta mean accuracy vs reference (higher is better)", fontsize=11)
    ax.set_ylabel("Delta worst-client risk vs reference (lower is better)", fontsize=11)
    ax.set_title("Accuracy-Risk Tradeoff Map", fontsize=13, pad=10)
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_xlim(data["delta_mean_acc"].min() - 0.006, data["delta_mean_acc"].max() + 0.008)
    ax.set_ylim(data["delta_worst_risk"].min() - 0.004, data["delta_worst_risk"].max() + 0.004)
    fig.tight_layout()
    fig.savefig(OUT / "final_accuracy_risk_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def _comm_vs_risk(df: pd.DataFrame) -> None:
    data = df[df["active_coverage"].notna()].copy()
    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=220)
    for _, row in data.iterrows():
        ax.scatter(row["active_coverage"], row["delta_worst_risk"], s=90, color=_color(row), edgecolor="white", linewidth=0.8)
        xoff = -8 if row["active_coverage"] > 0.85 else 6
        ha = "right" if row["active_coverage"] > 0.85 else "left"
        ax.annotate(
            row["label"].replace("\n", " "),
            (row["active_coverage"], row["delta_worst_risk"]),
            xytext=(xoff, 4),
            textcoords="offset points",
            fontsize=8,
            ha=ha,
        )
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Active-coordinate coverage", fontsize=11)
    ax.set_ylabel("Delta worst-client risk vs reference (lower is better)", fontsize=11)
    ax.set_title("Communication-Risk Frontier", fontsize=13, pad=10)
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_xlim(-0.04, 1.08)
    fig.tight_layout()
    fig.savefig(OUT / "final_communication_vs_risk_delta.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
