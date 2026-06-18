# Shared Geometry Protocol

FedGeo is the producer of the shared geometry interface. FedAdapterManifold and
FedRisk should consume the files below without assuming any FedGeo server code.

## Output Directory

Every run writes:

```text
geometry_outputs/
client_signatures_round_{t}.pkl
d_geo_round_{t}.npy
geometry_graph_round_{t}.npy
novelty_scores_round_{t}.csv
coverage_deficit_round_{t}.csv
prototypes_round_{t}.pkl
```

FedRisk per-sample prediction artifacts are written separately, without
changing the `geometry_outputs/` contract:

```text
fedrisk_artifacts/
model_outputs_round_{t}.npz
```

Each NPZ contains raw pre-temperature logits and client ids for non-overlapping
per-client calibration/test splits:

```text
cal_logits, cal_labels, cal_client_ids
test_logits, test_labels, test_client_ids
cal_features, test_features
class_names
```

`cal_features` and `test_features` use the same visual feature layer `h(x)` as
FedGeo prototypes and signatures. `class_names` is included when the dataset
exposes class names or `data.class_names` is configured.

FedGeo may also write optional risk-oriented geometry features:

```text
risk_geo_scores_round_{t}.csv
label_breadth_scores_round_{t}.csv
feature_energy_deficit_round_{t}.csv
```

These are backward-compatible additions for FedRisk. `d_geo` remains the
pairwise visual geometry distance used for conflict and manifold structure.
`risk_geo_score` is a client-level score designed for label-skew risk, where
raw graph isolation can be confounded by how broad a client's label support is.
`feature_energy_deficit` is useful for pretrained domain features where hard
non-natural domains can have low prototype activation energy.

## ClientVisualSignature

`client_signatures_round_{t}.pkl` stores a list of
`fedgeo.geometry.ClientVisualSignature` objects with this protocol:

```python
{
    "client_id": int,
    "round_id": int,
    "prototypes": Dict[int, Tensor],
    "variances": Dict[int, Tensor],
    "radii": Dict[int, float],
    "uncertainties": Dict[int, float],
    "counts": Dict[int, int],
    "label_histogram": Tensor,
}
```

All tensors are CPU tensors at export time.

## Required Run Logs

Every method result folder includes:

```text
config.yaml
metrics.csv
per_client_metrics.csv
diagnostics.csv
hypothesis_summary.csv
hypothesis_report.md
aggregation_weights.csv
communication.csv
figures/
```

The CSV logs include:

- `method`
- `seed`
- `dataset`
- `heterogeneity`
- `round`

## Hypothesis Support Output

Every project should state whether a run supports the shared idea:

> visual client distribution geometry predicts update conflict, client drift,
> negative transfer, worst-client risk, and minority-domain underperformance.

FedGeo writes:

- `hypothesis_summary.csv`: one row per evidence target, including mean
  correlation, positive round fraction, and support level.
- `hypothesis_report.md`: human-readable conclusion.

Support labels are deliberately conservative. `preliminary_support` means the
run is directionally supportive, not that the hypothesis is proven.

## Method Names

Shared method names should use these canonical snake-case identifiers:

- `fedavg`
- `fedprox`
- `random_k`
- `topk`
- `utility_only`
- `fedgeo_diag`
- `fedgeo_agg`
- `fedgeo_comm`
- `fedgeo_fair`
- `fedgeo_full`

`fedprox` must log a positive `fedprox_mu` in `aggregation_weights.csv`.
Sparse communication methods should log `budget_fraction`,
`sent_coordinates`, and `total_coordinates` in `communication.csv`.

FedGeo method configs may also include optimization-only controls such as
`anchor_alpha`, `warmup_rounds`, `guard_enabled`, and
`performance_risk_weight`. These change aggregation behavior but do not change
the shared `geometry_outputs/` files. Downstream projects should treat them as
method metadata in `config.yaml`, not as part of the geometry protocol.

## Coverage And Risk Semantics

Coverage deficit is not only a label-histogram score. In FedGeo it combines:

- class presence deficit: classes present in fewer clients are less covered
- sample scarcity: low local class counts are fragile
- visual uncertainty and radius: diffuse local class features are harder modes
- same-class prototype isolation: a class prototype far from other clients is
  under-covered in visual space
- graph coverage deficit: clients far from others in `d_geo` have weak visual
  support from the federation

For domain-skew datasets, graph coverage can receive a larger weight because
minority-domain underperformance is usually a visual-geometry coverage problem,
not merely a global label-frequency problem.

For CIFAR/MedMNIST-style label skew, graph isolation is a strong conflict
signal but can be the wrong local-risk signal: isolated narrow-label clients can
be easier local tasks. Those configs should use low/no graph weight for
coverage risk and consume `risk_geo_score`, which combines label-support
breadth with no/low-graph coverage deficit.

## Local Dataset Rule

All projects should prefer local datasets before network download. FedGeo does
this through config-driven discovery:

- first check `data.root`
- then optional `data.local_search_roots`
- then workspace parent folders when `data.search_workspace_parents=true`

No project should hard-code a machine-specific dataset path in source code.

## Loading

```python
from fedgeo.geometry import load_round_geometry_outputs

round_geo = load_round_geometry_outputs("results/fedavg_debug_cifar10/geometry_outputs", round_id=0)
d_geo = round_geo["d_geo"]
graph = round_geo["geometry_graph"]
signatures = round_geo["client_signatures"]
```
