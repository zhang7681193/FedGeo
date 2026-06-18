"""Export FedAdapterManifold-ready geometry quality reports and graph controls."""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedgeo.diagnostics.metrics import pearson_corr
from fedgeo.geometry.distances import upper_triangle_pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build geometry QA package for FedAdapterManifold.")
    parser.add_argument("--dataset", required=True, help="Dataset label for summary rows.")
    parser.add_argument("--round-id", type=int, required=True, help="Geometry round to inspect.")
    parser.add_argument("--output-dir", required=True, help="Aggregate report output directory.")
    parser.add_argument("--run-dir", action="append", default=[], help="Method run directory containing geometry_outputs/.")
    parser.add_argument("--knn-k", type=int, default=None, help="k for kNN graph negative control.")
    parser.add_argument("--threshold-quantile", type=float, default=0.5, help="Distance quantile for threshold graph.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dirs = [Path(path) for path in args.run_dir]
    if not run_dirs:
        raise SystemExit("At least one --run-dir is required.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    quality_rows: list[dict[str, Any]] = []
    variant_rows: list[dict[str, Any]] = []
    signatures_by_seed: dict[str, list[Any]] = {}
    for run_dir in run_dirs:
        row, variants, signatures = _process_run(
            run_dir=run_dir,
            dataset=args.dataset,
            round_id=args.round_id,
            knn_k=args.knn_k,
            threshold_quantile=args.threshold_quantile,
        )
        quality_rows.append(row)
        variant_rows.extend(variants)
        signatures_by_seed[str(row["seed"])] = signatures

    _write_csv(output_dir / "geometry_quality_summary.csv", quality_rows)
    _write_csv(output_dir / "graph_variant_summary.csv", variant_rows)
    _write_markdown_summary(output_dir / "geometry_quality_report.md", args.dataset, args.round_id, quality_rows, variant_rows)
    _write_prototype_stability(output_dir, args.dataset, args.round_id, signatures_by_seed)
    print(f"Wrote FedAdapter geometry package to {output_dir}")
    return 0


def _process_run(
    *,
    run_dir: Path,
    dataset: str,
    round_id: int,
    knn_k: int | None,
    threshold_quantile: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[Any]]:
    geom_dir = run_dir / "geometry_outputs"
    if not geom_dir.exists():
        raise SystemExit(f"Missing geometry_outputs directory: {geom_dir}")

    distance = _load_npy(geom_dir / f"d_geo_round_{round_id}.npy")
    graph = _load_npy(geom_dir / f"geometry_graph_round_{round_id}.npy")
    conflict = _load_conflict(run_dir, round_id)
    novelty = _read_score_csv(geom_dir / f"novelty_scores_round_{round_id}.csv", "novelty_score")
    coverage = _read_score_csv(geom_dir / f"coverage_deficit_round_{round_id}.csv", "coverage_deficit")
    signatures = _load_pickle(geom_dir / f"client_signatures_round_{round_id}.pkl")

    metadata = _metadata_from_scores(geom_dir / f"novelty_scores_round_{round_id}.csv")
    seed = str(metadata.get("seed", _infer_seed(run_dir)))
    method = str(metadata.get("method", run_dir.name))
    heterogeneity = str(metadata.get("heterogeneity", ""))

    offdiag = _offdiag(distance)
    graph_offdiag = _offdiag(graph)
    row_sums = np.sum(graph, axis=1) if graph.ndim == 2 else np.empty(0, dtype=float)
    diag = np.diag(graph).astype(float) if graph.ndim == 2 else np.empty(0, dtype=float)
    offdiag_mass = row_sums - diag if row_sums.size and diag.size == row_sums.size else np.empty(0, dtype=float)
    edge_eps = 1e-12
    edge_density = float(np.mean(graph_offdiag > edge_eps)) if graph_offdiag.size else 0.0
    effective_edge_density = float(np.mean(graph_offdiag > 1e-3)) if graph_offdiag.size else 0.0
    effective_neighbor_count = float(np.mean(np.sum(_offdiag_masked(graph, threshold=1e-3), axis=1))) if graph.ndim == 2 else 0.0
    graph_underflow = bool(np.any(~np.isfinite(graph)) or np.any(row_sums <= edge_eps))
    all_zero_edges = bool(graph_offdiag.size and np.all(graph_offdiag <= edge_eps))
    complete_degenerate = bool(graph_offdiag.size and np.all(graph_offdiag > edge_eps) and np.std(graph_offdiag) <= 1e-8)
    uniform_like = bool(graph_offdiag.size and np.std(graph_offdiag) <= 1e-6)

    corr = 0.0
    if conflict is not None and conflict.shape == distance.shape:
        corr = pearson_corr(upper_triangle_pairs(distance), upper_triangle_pairs(conflict))

    row = {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "round": round_id,
        "run_dir": str(run_dir),
        "geometry_dir": str(geom_dir),
        "num_clients": int(distance.shape[0]) if distance.ndim == 2 else 0,
        "d_geo_update_conflict_corr": float(corr),
        "graph_edge_density": edge_density,
        "graph_effective_edge_density_1e3": effective_edge_density,
        "graph_effective_neighbor_count_1e3": effective_neighbor_count,
        "graph_self_weight_mean": float(np.mean(diag)) if diag.size else 0.0,
        "graph_offdiag_mass_mean": float(np.mean(offdiag_mass)) if offdiag_mass.size else 0.0,
        "d_geo_mean": float(np.mean(offdiag)) if offdiag.size else 0.0,
        "d_geo_std": float(np.std(offdiag)) if offdiag.size else 0.0,
        "novelty_mean": float(np.mean(novelty)) if novelty.size else 0.0,
        "novelty_std": float(np.std(novelty)) if novelty.size else 0.0,
        "coverage_deficit_mean": float(np.mean(coverage)) if coverage.size else 0.0,
        "coverage_deficit_std": float(np.std(coverage)) if coverage.size else 0.0,
        "graph_min": float(np.min(graph)) if graph.size else 0.0,
        "graph_max": float(np.max(graph)) if graph.size else 0.0,
        "graph_row_sum_min": float(np.min(row_sums)) if row_sums.size else 0.0,
        "graph_row_sum_max": float(np.max(row_sums)) if row_sums.size else 0.0,
        "graph_underflow": int(graph_underflow),
        "all_zero_edge_degenerate": int(all_zero_edges),
        "complete_graph_degenerate": int(complete_degenerate),
        "uniform_complete_like": int(uniform_like),
        "heterogeneity": heterogeneity,
    }

    variants = _write_graph_variants(
        geom_dir=geom_dir,
        dataset=dataset,
        method=method,
        seed=seed,
        round_id=round_id,
        distance=distance,
        graph=graph,
        knn_k=knn_k,
        threshold_quantile=threshold_quantile,
    )
    _write_csv(geom_dir / f"geometry_quality_round_{round_id}.csv", [row])
    _write_csv(geom_dir / f"graph_variant_summary_round_{round_id}.csv", variants)
    _write_per_run_markdown(geom_dir / f"geometry_quality_round_{round_id}.md", row, variants)
    return row, variants, signatures


def _write_graph_variants(
    *,
    geom_dir: Path,
    dataset: str,
    method: str,
    seed: str,
    round_id: int,
    distance: np.ndarray,
    graph: np.ndarray,
    knn_k: int | None,
    threshold_quantile: float,
) -> list[dict[str, Any]]:
    n = int(distance.shape[0])
    if knn_k is None:
        knn_k = max(1, int(round(np.sqrt(max(n, 1)))))
    variant_dir = geom_dir / f"graph_variants_round_{round_id}"
    variant_dir.mkdir(parents=True, exist_ok=True)

    variants = {
        "fedgeo_graph": graph,
        "knn_graph": _knn_graph(distance, k=knn_k),
        "threshold_graph": _threshold_graph(distance, quantile=threshold_quantile),
        "complete_graph": _complete_graph(n),
        "self_graph": np.eye(n, dtype=np.float32),
    }
    rows = []
    for name, matrix in variants.items():
        path = variant_dir / f"{name}_round_{round_id}.npy"
        np.save(path, matrix.astype(np.float32))
        offdiag = _offdiag(matrix)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "round": round_id,
                "variant": name,
                "path": str(path),
                "edge_density": float(np.mean(offdiag > 1e-12)) if offdiag.size else 0.0,
                "weight_mean": float(np.mean(offdiag)) if offdiag.size else 0.0,
                "weight_std": float(np.std(offdiag)) if offdiag.size else 0.0,
                "row_sum_min": float(np.min(np.sum(matrix, axis=1))) if matrix.size else 0.0,
                "row_sum_max": float(np.max(np.sum(matrix, axis=1))) if matrix.size else 0.0,
                "knn_k": int(knn_k) if name == "knn_graph" else "",
                "threshold_quantile": float(threshold_quantile) if name == "threshold_graph" else "",
            }
        )
    return rows


def _knn_graph(distance: np.ndarray, k: int) -> np.ndarray:
    n = int(distance.shape[0])
    if n <= 1:
        return np.eye(n, dtype=np.float32)
    k = min(max(int(k), 1), n - 1)
    weights = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        order = np.argsort(distance[i].astype(float))
        neighbors = [j for j in order if j != i][:k]
        if not neighbors:
            weights[i, i] = 1.0
            continue
        local = np.exp(-distance[i, neighbors].astype(float) / max(float(np.mean(distance[i, neighbors])), 1e-12))
        local = local / max(float(np.sum(local)), 1e-12)
        weights[i, neighbors] = local
    return weights.astype(np.float32)


def _threshold_graph(distance: np.ndarray, quantile: float) -> np.ndarray:
    n = int(distance.shape[0])
    if n <= 1:
        return np.eye(n, dtype=np.float32)
    offdiag = _offdiag(distance)
    threshold = float(np.quantile(offdiag, np.clip(float(quantile), 0.0, 1.0))) if offdiag.size else 0.0
    weights = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        neighbors = [j for j in range(n) if j != i and float(distance[i, j]) <= threshold]
        if not neighbors:
            neighbors = [int(np.argsort(np.where(np.arange(n) == i, np.inf, distance[i]))[0])]
        weights[i, neighbors] = 1.0 / max(len(neighbors), 1)
    return weights.astype(np.float32)


def _complete_graph(n: int) -> np.ndarray:
    if n <= 1:
        return np.eye(n, dtype=np.float32)
    matrix = np.ones((n, n), dtype=np.float32)
    np.fill_diagonal(matrix, 0.0)
    matrix /= max(n - 1, 1)
    return matrix


def _write_prototype_stability(
    output_dir: Path,
    dataset: str,
    round_id: int,
    signatures_by_seed: dict[str, list[Any]],
) -> None:
    class_rows: list[dict[str, Any]] = []
    client_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    seed_class_means: dict[str, dict[int, torch.Tensor]] = {}
    for seed, signatures in signatures_by_seed.items():
        seed_class_means[seed] = _seed_class_mean_prototypes(signatures)
        for signature in signatures:
            counts = {int(cls): int(count) for cls, count in signature.counts.items()}
            num_classes = int(signature.num_classes)
            missing = [cls for cls in range(num_classes) if counts.get(cls, 0) <= 0]
            missing_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "round": round_id,
                    "client_id": int(signature.client_id),
                    "num_classes": num_classes,
                    "missing_class_count": len(missing),
                    "observed_class_count": num_classes - len(missing),
                }
            )

    all_classes = sorted({cls for means in seed_class_means.values() for cls in means})
    for cls in all_classes:
        vectors = [(seed, means[cls]) for seed, means in seed_class_means.items() if cls in means]
        cosines = [_cosine(a, b) for (_sa, a), (_sb, b) in combinations(vectors, 2)]
        class_rows.append(
            {
                "dataset": dataset,
                "round": round_id,
                "class_id": cls,
                "num_seed_prototypes": len(vectors),
                "num_seed_pairs": len(cosines),
                "class_prototype_cosine_mean": float(np.mean(cosines)) if cosines else 0.0,
                "class_prototype_cosine_std": float(np.std(cosines)) if cosines else 0.0,
            }
        )

    grouped: dict[tuple[int, int], list[torch.Tensor]] = {}
    for signatures in signatures_by_seed.values():
        for signature in signatures:
            client_id = int(signature.client_id)
            for cls, prototype in signature.prototypes.items():
                if prototype is None or int(signature.counts.get(int(cls), 0)) <= 0:
                    continue
                grouped.setdefault((client_id, int(cls)), []).append(prototype.detach().float().cpu())
    for (client_id, cls), vectors in sorted(grouped.items()):
        stacked = torch.stack(vectors, dim=0)
        client_rows.append(
            {
                "dataset": dataset,
                "round": round_id,
                "client_id": client_id,
                "class_id": cls,
                "num_seed_prototypes": len(vectors),
                "per_client_prototype_variance": float(torch.mean(torch.var(stacked, dim=0, unbiased=False)).item()) if len(vectors) > 1 else 0.0,
                "per_client_prototype_norm_mean": float(torch.linalg.norm(stacked, dim=1).mean().item()),
            }
        )

    _write_csv(output_dir / f"prototype_class_stability_round_{round_id}.csv", class_rows)
    _write_csv(output_dir / f"prototype_client_variance_round_{round_id}.csv", client_rows)
    _write_csv(output_dir / f"prototype_missing_class_counts_round_{round_id}.csv", missing_rows)


def _seed_class_mean_prototypes(signatures: list[Any]) -> dict[int, torch.Tensor]:
    by_class: dict[int, list[torch.Tensor]] = {}
    weights: dict[int, list[float]] = {}
    for signature in signatures:
        for cls, prototype in signature.prototypes.items():
            count = int(signature.counts.get(int(cls), 0))
            if count <= 0 or prototype is None:
                continue
            by_class.setdefault(int(cls), []).append(prototype.detach().float().cpu())
            weights.setdefault(int(cls), []).append(float(count))
    means: dict[int, torch.Tensor] = {}
    for cls, vectors in by_class.items():
        stacked = torch.stack(vectors, dim=0)
        weight = torch.as_tensor(weights[cls], dtype=torch.float32).view(-1, 1)
        means[cls] = torch.sum(stacked * weight, dim=0) / torch.clamp(weight.sum(), min=1e-12)
    return means


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.flatten().float()
    right = right.flatten().float()
    denom = torch.linalg.norm(left) * torch.linalg.norm(right)
    if float(denom.item()) <= 1e-12:
        return 0.0
    return float(torch.dot(left, right).item() / denom.item())


def _write_markdown_summary(
    path: Path,
    dataset: str,
    round_id: int,
    quality_rows: list[dict[str, Any]],
    variant_rows: list[dict[str, Any]],
) -> None:
    lines = [
        f"# FedAdapter Geometry Quality: {dataset}",
        "",
        f"- Round: `{round_id}`",
        f"- Runs: `{len(quality_rows)}`",
        "",
        "## Per-Seed Quality",
        "",
        "| Seed | Method | d_geo/conflict | d_geo mean | d_geo std | Edge density | Eff. density | Self weight | Novelty mean | Coverage mean | Degenerate? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in quality_rows:
        degenerate = bool(row["graph_underflow"] or row["all_zero_edge_degenerate"] or row["complete_graph_degenerate"])
        lines.append(
            f"| {row['seed']} | {row['method']} | {row['d_geo_update_conflict_corr']:.4f} | "
            f"{row['d_geo_mean']:.4f} | {row['d_geo_std']:.4f} | {row['graph_edge_density']:.4f} | "
            f"{row['graph_effective_edge_density_1e3']:.4f} | {row['graph_self_weight_mean']:.4f} | "
            f"{row['novelty_mean']:.4f} | {row['coverage_deficit_mean']:.4f} | {int(degenerate)} |"
        )
    lines.extend(["", "## Graph Variants", "", f"- Variant rows written: `{len(variant_rows)}`"])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_per_run_markdown(path: Path, row: dict[str, Any], variants: list[dict[str, Any]]) -> None:
    degenerate = bool(row["graph_underflow"] or row["all_zero_edge_degenerate"] or row["complete_graph_degenerate"])
    lines = [
        "# Geometry Quality",
        "",
        f"- Dataset: `{row['dataset']}`",
        f"- Method: `{row['method']}`",
        f"- Seed: `{row['seed']}`",
        f"- Round: `{row['round']}`",
        f"- d_geo -> update conflict correlation: `{row['d_geo_update_conflict_corr']:.4f}`",
        f"- Graph edge density: `{row['graph_edge_density']:.4f}`",
        f"- Graph effective edge density (>1e-3): `{row['graph_effective_edge_density_1e3']:.4f}`",
        f"- Graph self weight mean: `{row['graph_self_weight_mean']:.4f}`",
        f"- Graph offdiag mass mean: `{row['graph_offdiag_mass_mean']:.4f}`",
        f"- d_geo mean/std: `{row['d_geo_mean']:.4f}` / `{row['d_geo_std']:.4f}`",
        f"- Novelty mean/std: `{row['novelty_mean']:.4f}` / `{row['novelty_std']:.4f}`",
        f"- Coverage deficit mean/std: `{row['coverage_deficit_mean']:.4f}` / `{row['coverage_deficit_std']:.4f}`",
        f"- Graph underflow: `{bool(row['graph_underflow'])}`",
        f"- All-zero edge degeneration: `{bool(row['all_zero_edge_degenerate'])}`",
        f"- Complete/uniform degeneration: `{degenerate}`",
        "",
        "## Graph Variants",
        "",
    ]
    for variant in variants:
        lines.append(
            f"- `{variant['variant']}`: density={variant['edge_density']:.4f}, "
            f"row_sum=[{variant['row_sum_min']:.4f}, {variant['row_sum_max']:.4f}], path=`{variant['path']}`"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_npy(path: Path) -> np.ndarray:
    if not path.exists():
        raise SystemExit(f"Missing required matrix: {path}")
    return np.load(path)


def _load_pickle(path: Path):
    if not path.exists():
        raise SystemExit(f"Missing required pickle: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def _load_conflict(run_dir: Path, round_id: int) -> np.ndarray | None:
    candidates = [
        run_dir / "diagnostics" / f"update_conflict_round_{round_id}.npy",
        run_dir / "update_conflict_round_last.npy",
    ]
    for path in candidates:
        if path.exists():
            return np.load(path)
    return None


def _read_score_csv(path: Path, column: str) -> np.ndarray:
    if not path.exists():
        return np.empty(0, dtype=float)
    frame = pd.read_csv(path)
    if column not in frame.columns:
        return np.empty(0, dtype=float)
    return frame[column].astype(float).to_numpy()


def _metadata_from_scores(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if frame.empty:
        return {}
    row = frame.iloc[0].to_dict()
    return {key: row.get(key) for key in ["method", "seed", "dataset", "heterogeneity", "round"] if key in row}


def _infer_seed(run_dir: Path) -> str:
    for part in [run_dir.name, run_dir.parent.name]:
        if "seed" in part:
            return part.rsplit("seed", 1)[-1].strip("_")
    return ""


def _offdiag(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[0] <= 1:
        return np.empty(0, dtype=float)
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix.astype(float)[mask]


def _offdiag_masked(matrix: np.ndarray, threshold: float) -> np.ndarray:
    if matrix.ndim != 2:
        return np.zeros_like(matrix, dtype=bool)
    mask = matrix.astype(float) > float(threshold)
    np.fill_diagonal(mask, False)
    return mask


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
