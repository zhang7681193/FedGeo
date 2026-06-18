# FedGeo Code Release Notes

This repository package contains the FedGeo implementation, experiment configs, analysis scripts, and manuscript source files for:

**FedGeo: Client Neural Representation Geometry for Robust and Reliable Federated Visual Learning**

## Included

- `fedgeo/`: modular PyTorch code for FL training, geometry extraction, diagnostics, communication controls, and FedRisk artifact export.
- `configs/`: YAML configs for CIFAR, PACS, OfficeHome, DomainNetMini, OfficeCaltech, BloodMNIST, CLIP audit, and final comparison settings.
- `scripts/`: analysis, table-building, artifact checks, and reproducibility helpers.
- `docs/`: project notes and protocol documentation.
- `paper/nn_submission/`: manuscript LaTeX source, references, tables, and figure source assets.

## Excluded

The release intentionally excludes local raw datasets, generated result folders, temporary files, and submission-system upload bundles:

- `data/`
- `data_medmnist/`
- `results/`
- `tmp/`
- `paper/nn_submission/submission_upload/`

Raw benchmark images should be obtained from their official providers under the original licenses.

## Reproducibility

The manuscript reports reproducibility through YAML configs, copied config logs, seed-level derived metrics, geometry outputs, and table-generation scripts. The public release is intended to host code, configurations, table-generation scripts, derived logs, and reproduction commands. Large raw datasets and full generated result directories are not redistributed in the repository.

## Submission Note

The Neural Networks manuscript states that the code, configuration files, table-generation scripts, seed-level derived logs, and reproduction commands are being prepared for public GitHub release. During review, the corresponding source and artifact package can be provided through the submission system or a review link if requested.
