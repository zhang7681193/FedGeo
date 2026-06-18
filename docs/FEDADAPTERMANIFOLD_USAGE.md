# FedAdapterManifold Usage

FedAdapterManifold can start once FedGeo has stable positive
`d_geo -> update conflict` evidence. Current evidence supports starting:
geometry-conflict correlations are positive across CIFAR-10, PACS, and
DomainNetMini debug/full-data runs, while the risk-oriented geometry score is
available separately for risk conditioning.

## Inputs

Use a FedGeo method run directory:

```text
results/<run>/<method>/geometry_outputs/
```

Load:

- `geometry_graph_round_{t}.npy`: client manifold adjacency
- `d_geo_round_{t}.npy`: pairwise geometry distances
- `prototypes_round_{t}.pkl`: class-conditional prototype anchors
- `client_signatures_round_{t}.pkl`: complete visual signatures
- `novelty_scores_round_{t}.csv`: client novelty prior

## Python Interface

```python
from fedgeo.interop import load_fedadaptermanifold_inputs

inputs = load_fedadaptermanifold_inputs(
    "results/cifar10_methods_micro_seed0/fedgeo_full/geometry_outputs",
    round_id=2,
)

A = inputs["geometry_graph"]
d_geo = inputs["d_geo"]
prototypes = inputs["prototypes"]
```

## First FedAdapterManifold Experiments

Start with:

1. Use `geometry_graph` as client-neighborhood weights for adapter sharing.
2. Use `prototypes` as class-conditional anchors for adapter routing.
3. Compare adapter mixing against FedAvg and FedGeo-Diag.
4. Report whether adapter sharing reduces update conflict and worst-client risk.

Do not claim final improvement from micro runs; use them only to validate the
manifold interface.

For domain-skew experiments, keep the manifold interface based on `d_geo` and
`geometry_graph`, but use `risk_geo_scores_round_{t}.csv` only as an auxiliary
rare-mode or fairness prior. This avoids mixing the conflict geometry and the
risk geometry into one opaque signal.
