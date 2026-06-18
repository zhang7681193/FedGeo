# FedGeo

FedGeo is a modular PyTorch federated learning codebase for testing whether
client class-conditional visual distribution geometry predicts and controls
heterogeneous FL failure modes.

The central reusable interface is `fedgeo.geometry.ClientVisualSignature`.
It exports per-client, per-round visual geometry that downstream projects such
as FedAdapterManifold and FedRisk can import without depending on the FL server.

## Implemented Scope

- YAML config loading and reproducible seed control
- Client/server abstraction with per-client train and eval
- FedAvg, FedProx hook, Random-k, Top-k, Utility-only
- FedGeo-Diag, FedGeo-Agg, FedGeo-Comm, FedGeo-Fair, FedGeo-Full
- SimpleCNN and CIFAR-style ResNet18
- CIFAR-10 Dirichlet label-skew partitioning
- Visual signatures with prototypes, diagonal variances, radii,
  uncertainties, counts, and label histograms
- Geometry distance matrix and row-softmax geometry graph
- Update conflict, drift, accuracy drop, novelty, coverage deficit, and
  correlations
- CSV logging, `.npy` exports, and required figures

## Setup

Create an ML environment with PyTorch and torchvision, then install:

```bash
pip install -r requirements.txt
```

## Minimum Debug Run

```bash
python -m fedgeo.train --config configs/debug.yaml
```

`configs/debug.yaml` runs CIFAR-10 with 10 clients, label skew, SimpleCNN,
5 rounds, 1 local epoch, and these methods:

- FedAvg
- FedProx
- Random-k
- Top-k
- Utility-only
- FedGeo-Diag
- FedGeo-Agg
- FedGeo-Comm
- FedGeo-Fair
- FedGeo-Full

When multiple methods are configured, outputs are written under:

```text
results/debug_cifar10/<method>/
```

Each method directory contains:

```text
metrics.csv
diagnostics.csv
per_client_metrics.csv
hypothesis_summary.csv
hypothesis_report.md
geometry.csv
aggregation_weights.csv
communication.csv
distance_matrix_round_last.npy
update_conflict_round_last.npy
figures/
geometry_outputs/
```

The stable downstream geometry interface is:

```text
geometry_outputs/
client_signatures_round_{t}.pkl
d_geo_round_{t}.npy
geometry_graph_round_{t}.npy
novelty_scores_round_{t}.csv
coverage_deficit_round_{t}.csv
prototypes_round_{t}.pkl
risk_geo_scores_round_{t}.csv        # optional FedRisk feature
label_breadth_scores_round_{t}.csv   # optional FedRisk feature
```

The exact shared protocol is documented in
`docs/SHARED_GEOMETRY_PROTOCOL.md`.

Every run also states whether the observed diagnostics support the FedGeo
hypothesis. `hypothesis_summary.csv` contains machine-readable evidence rows,
and `hypothesis_report.md` gives a concise interpretation. The label
`preliminary_support` means the observed correlations are consistently positive
inside that run; it is not treated as final scientific proof without more seeds,
datasets, and baselines.

Coverage deficit is graph-aware by default. It combines label/class support,
local sample scarcity, feature uncertainty/radius, same-class prototype
isolation, and geometry-graph coverage. This keeps FedGeo-Fair/FedGeo-Full
focused on rare visual modes rather than only rare labels.

## Method Comparison

Use the micro config for quick method-family checks:

```bash
python -m fedgeo.train --config configs/cifar10_methods_micro.yaml --seeds 0
python scripts/summarize_experiments.py results/cifar10_methods_micro_seed0
```

This writes `method_comparison.csv` and `method_comparison_report.md`. The
micro config is only a fast diagnostic; accuracy is expected to be weak because
it intentionally caps each client to 64 train samples.

## Geometry API

Use the geometry module independently:

```python
from fedgeo.geometry import (
    ClientVisualSignature,
    compute_client_visual_signature,
    compute_distance_matrix,
    build_geometry_graph,
    compute_novelty_scores,
    compute_coverage_deficit_scores,
    load_round_geometry_outputs,
)
```

The geometry module exports:

- signatures as JSON/CSV rows
- distance matrices as NumPy arrays
- geometry graphs as NumPy arrays
- novelty scores
- coverage deficit scores
- risk-oriented geometry scores for label-skew risk
- label breadth scores

## Datasets

The dataset factory starts with CIFAR-10 and domain image-folder datasets for
PACS, Office-Home, and DomainNet. MedMNIST is supported through the optional
`medmnist` package. Dataset roots, domain names, image sizes, and splits are
config-driven rather than hard-coded.

By default, loaders prefer local data. They check `data.root`, optional
`data.local_search_roots`, and workspace parent folders for known dataset
markers before attempting a download. For CIFAR-10, the marker is
`cifar-10-batches-py`; for domain datasets, the loader searches for configured
dataset/domain directory names.

Useful local-data config keys:

```yaml
data:
  root: data
  download: true
  search_local: true
  search_workspace_parents: true
  local_search_roots: []
```

## Notes

The geometry quantities are intentionally measured before each client's local
update by default, so diagnostics can test whether visual distribution geometry
predicts subsequent update conflict, drift, and risk. This behavior is
controlled by `geometry.extract_on` in the config.
