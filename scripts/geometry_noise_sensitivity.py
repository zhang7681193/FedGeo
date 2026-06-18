from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate light geometry noise sensitivity.")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--round", type=int, default=9)
    parser.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.01, 0.05, 0.10])
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--output-dir", default="results/pami_revision_stats/geometry_noise_sensitivity")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(0)
    for run_dir in [Path(path) for path in args.run_dirs]:
        d_path = run_dir / "diagnostics" / f"d_geo_round_{args.round}.npy"
        c_path = run_dir / "diagnostics" / f"update_conflict_round_{args.round}.npy"
        if not d_path.exists():
            d_path = run_dir / "geometry_outputs" / f"d_geo_round_{args.round}.npy"
        if not c_path.exists():
            c_path = run_dir / "update_conflict_round_last.npy"
        if not d_path.exists() or not c_path.exists():
            raise SystemExit(f"Missing geometry/conflict matrices for {run_dir}")
        distance = np.load(d_path).astype(float)
        conflict = np.load(c_path).astype(float)
        base_graph = _graph(distance, args.tau)
        scale = float(np.std(_upper(distance)))
        for frac in args.noise:
            corrs = []
            graph_l1 = []
            for _ in range(max(1, args.trials)):
                noisy = _noisy_symmetric(distance, rng, frac * scale)
                corrs.append(_pearson(_upper(noisy), _upper(conflict)))
                graph_l1.append(float(np.mean(np.abs(_graph(noisy, args.tau) - base_graph))))
            rows.append(
                {
                    "run_dir": str(run_dir),
                    "noise_fraction_of_dgeo_std": frac,
                    "round": args.round,
                    "trials": args.trials,
                    "corr_mean": float(np.mean(corrs)),
                    "corr_std": float(np.std(corrs, ddof=1)) if len(corrs) > 1 else 0.0,
                    "graph_l1_mean": float(np.mean(graph_l1)),
                    "graph_l1_std": float(np.std(graph_l1, ddof=1)) if len(graph_l1) > 1 else 0.0,
                }
            )
    _write_csv(output_dir / "geometry_noise_sensitivity.csv", rows)
    _write_summary(output_dir / "geometry_noise_sensitivity_summary.csv", rows)
    _write_tex(Path("paper/pami_submission/tables/tab_geometry_noise_sensitivity.tex"), rows)
    print(f"Wrote noise sensitivity to {output_dir}")


def _upper(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[0] <= 1:
        return np.empty(0)
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def _noisy_symmetric(matrix: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=matrix.shape)
    noise = (noise + noise.T) / 2.0
    np.fill_diagonal(noise, 0.0)
    out = np.maximum(matrix + noise, 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def _graph(distance: np.ndarray, tau: float) -> np.ndarray:
    tau = max(float(tau), 1e-12)
    logits = -distance / tau
    np.fill_diagonal(logits, -np.inf)
    maxes = np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits - maxes)
    exp[~np.isfinite(exp)] = 0.0
    denom = np.sum(exp, axis=1, keepdims=True)
    return np.divide(exp, np.clip(denom, 1e-12, None))


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return 0.0
    x = x.astype(float)
    y = y.astype(float)
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def _write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(path: Path, rows: list[dict[str, float | str]]) -> None:
    out = []
    for frac in sorted({float(row["noise_fraction_of_dgeo_std"]) for row in rows}):
        selected = [row for row in rows if float(row["noise_fraction_of_dgeo_std"]) == frac]
        out.append(
            {
                "noise_fraction_of_dgeo_std": frac,
                "num_runs": len(selected),
                "corr_mean": float(np.mean([float(row["corr_mean"]) for row in selected])),
                "graph_l1_mean": float(np.mean([float(row["graph_l1_mean"]) for row in selected])),
            }
        )
    _write_csv(path, out)


def _write_tex(path: Path, rows: list[dict[str, float | str]]) -> None:
    summary = []
    for frac in sorted({float(row["noise_fraction_of_dgeo_std"]) for row in rows}):
        selected = [row for row in rows if float(row["noise_fraction_of_dgeo_std"]) == frac]
        summary.append(
            (
                frac,
                float(np.mean([float(row["corr_mean"]) for row in selected])),
                float(np.mean([float(row["graph_l1_mean"]) for row in selected])),
            )
        )
    lines = [
        "\\begin{tabular}{rrr}",
        "\\toprule",
        "Noise scale & Mean $d_{geo}$--conflict corr & Mean graph $L_1$ change \\\\",
        "\\midrule",
    ]
    for frac, corr, graph_l1 in summary:
        lines.append(f"{frac:.2f} $\\sigma_d$ & {corr:.4f} & {graph_l1:.4f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
