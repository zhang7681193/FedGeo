# FedRisk Usage

FedRisk can consume FedGeo outputs now. Current multi-seed evidence is strongest
when FedRisk uses the risk-oriented geometry features, especially
`risk_geo_score` and `feature_energy_deficit`, rather than raw mean `d_geo`
alone. Raw `d_geo` remains important for conflict/manifold structure.

## Inputs

Use a FedGeo method run directory:

```text
results/<run>/<method>/
```

Load geometry from:

```text
geometry_outputs/
```

Load per-sample raw model outputs from:

```text
fedrisk_artifacts/model_outputs_round_{t}.npz
```

The NPZ fields are:

- `cal_logits`, `cal_labels`, `cal_client_ids`
- `test_logits`, `test_labels`, `test_client_ids`
- `cal_features`, `test_features`
- optional `class_names`

The cal/test split is made inside each client's eval subset, so FedRisk can
compute client-wise coverage, worst-client coverage gap, and set size without
sample overlap. Logits are raw model logits before temperature scaling.

Join with:

- `per_client_metrics.csv`: `client_risk`, `accuracy_drop`, `drift_norm`,
  `label_support_risk`, `label_complexity`, `risk_geo_score`
- `diagnostics.csv`: round-level geometry-risk correlations
- `hypothesis_summary.csv`: run-level support labels

## Python Interface

```python
from fedgeo.interop import load_fedrisk_inputs

inputs = load_fedrisk_inputs(
    "results/cifar10_methods_micro_seed0/fedgeo_full/geometry_outputs",
    round_id=2,
)

risk_features = {
    "mean_geo_distance": inputs["mean_geo_distance"],
    "novelty_scores": inputs["novelty_scores"],
    "coverage_deficit": inputs["coverage_deficit"],
    "risk_geo_scores": inputs["risk_geo_scores"],
    "label_breadth_scores": inputs["label_breadth_scores"],
    "feature_energy_deficit": inputs["feature_energy_deficit"],
}

from fedgeo.interop import load_fedrisk_model_outputs

artifacts = load_fedrisk_model_outputs(
    "results/cifar10_methods_micro_seed0/fedgeo_full/fedrisk_artifacts/model_outputs_round_2.npz"
)
```

For CIFAR/MedMNIST label skew, use `risk_geo_scores` as the primary geometry
risk feature. Raw `mean_geo_distance` is primarily a conflict signal and can be
confounded by label-support breadth. For PACS/OfficeHome/DomainNet-style domain
skew with pretrained visual features, include `feature_energy_deficit` because
hard minority domains can have low prototype activation energy even when raw
pairwise distance is not positively correlated with risk.

## First FedRisk Experiments

Start with:

1. Predict next-round `client_risk` from `risk_geo_score`, mean `d_geo`,
   novelty, coverage deficit, label breadth, uncertainty, and drift.
2. Compare geometry-only features against label-histogram-only features.
3. Report worst-client calibration and minority-domain underperformance.
4. Use the FedGeo multi-seed reports to choose whether raw distance,
   risk-oriented geometry, or feature-energy geometry is the primary risk
   conditioning signal for a dataset.

## Command Pattern

```bash
python scripts/run_fedrisk_geometry_conformal.py \
  --artifacts results/.../fedrisk_artifacts/model_outputs_round_4.npz \
  --geometry-dir results/.../geometry_outputs \
  --round 4

python scripts/run_fedrisk_risk_conditioned_conformal.py \
  --artifacts results/.../fedrisk_artifacts/model_outputs_round_4.npz \
  --geometry-dir results/.../geometry_outputs \
  --risk-scores-path results/.../fedrisk_risk_diagnostics/risk_scores.csv \
  --round 4 \
  --risk-target coverage_deficit \
  --risk-method geometry_only
```
