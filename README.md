# MechCube

Structured tensor representations of finite-element crack-tip fields for stress intensity factor prediction.

This repository is the private peer-review code base for the manuscript **“MechCube: Tensor-Decomposed Representations of Finite-Element Crack-Tip Fields for Stress Intensity Factor Prediction.”** It contains the controlled first-paper analysis code, compact result summaries, split definitions, representative finite-element validation utilities, and publication-figure artifacts. It does not contain Paper B/EFM experiments or the full 122,339-record benchmark arrays.

## Overview

MechCube treats six-channel finite-element crack-tip stress/strain fields as extraction-order tensors, constructs compact representations, and predicts the Mode-I stress intensity factor with a matched Ridge model:

`FE field -> divide field and K_I by applied load -> fit representation on training data -> Ridge -> multiply prediction by load`

The `11 x 10` organization preserves extraction order; it is not claimed to be a verified physical node grid.

## Main representations

- **Raw-660:** all 110 locations and six channels.
- **Tucker-120:** training-only HOSVD with rank `(4, 10, 3)`.
- **Tucker-240:** training-only HOSVD with rank `(8, 10, 3)`.
- **HDMR-240:** 28 main-effect entries plus 212 training-only pair-branch coordinates.
- **EMPR-DAS-240:** sample-specific DAS supports, 28 `g0/g1/g2/g3` entries, and 212 training-only `g12/g13/g23` coordinates.
- **PCA-240:** matched unstructured negative control.
- **Parameter-only:** degree-3 polynomial Ridge control using geometry, hole state, angle, and crack length.

Historical CNN and fixed-rank CP code is isolated under `legacy/` and is not part of the controlled ranking.

## Key methodological principles

- Split by load family so all load levels of a physical family remain together.
- Divide fields and targets by applied load before any representation is fitted.
- Fit means, scales, Tucker/PCA/pair bases, and Ridge hyperparameters on development data only.
- Use the same Ridge prediction protocol for the primary representation comparison.
- Report grouped, low-data, held-out-angle, and six-stratum geometry-transfer results separately.
- Treat the 54-run Abaqus campaign as representative validation, not full-corpus convergence proof.

## Repository structure

- `src/mechcube/`: reusable normalization, representation, split-safety, and metric utilities.
- `scripts/`: user-facing entry points and audited V4 source snapshots in `scripts/controlled/`.
- `configs/`: machine-readable definitions of the locked protocols.
- `manifests/`: schema, compact split definitions, validation metadata, and excluded-data checksums.
- `results/`: small summaries and regression fixtures; per-sample predictions are excluded.
- `figures/`: publication PNGs and figure-generation provenance.
- `fe_validation/`: Abaqus model generation, ODB extraction, configs, summaries, and analysis scripts.
- `legacy/`: explicitly historical CNN, CP, and preprocessing sources.
- `docs/`: reproducibility, data, provenance, protocol, FE, and limitations documentation.
- `tests/`: lightweight unit and manuscript-result regression checks.

## Installation

Conda:

```bash
conda env create -f environment/environment.yml
conda activate mechcube
python -m pip install -e .
pytest
```

Pip:

```bash
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install -r environment/requirements.txt
python -m pip install -e .
pytest
```

## Quick start

Recreate audit tables and verify publication figures without ML retraining:

```bash
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
pytest tests/test_result_regression.py
```

Validate a locally supplied canonical manifest:

```bash
python scripts/validate_manifest.py data_external/canonical_manifest.csv
```

For a controlled ML rerun, place the two raw arrays and split archives under `data_external/` as documented in `docs/DATA_DESCRIPTION.md`, set `MECHCUBE_DATA_ROOT` if using another location, then run an entry point such as:

```bash
python scripts/run_grouped_cv.py --split data_external/splits/confirmatory_grouped_cv/confirmatory_grouped_fold0.npz --output results/generated/fold0.json
```

## Reproducing the paper

1. **Tables/figures from stored summaries:** no large data or retraining required; use `scripts/reproduce_tables.py`, `scripts/reproduce_figures.py`, and the regression tests.
2. **ML experiments:** requires the withheld benchmark arrays, canonical manifest, and split NPZ files listed in `manifests/checksums/data_checksums.csv`.
3. **Abaqus validation:** requires a separately licensed Abaqus/Standard 2024 installation; see `fe_validation/README.md`.

The paper-to-code map and exact expected values are in `docs/REPRODUCIBILITY.md`.

## Data

The full historical benchmark, large NumPy arrays, per-sample prediction archives, Abaqus ODBs, and checkpoints are not stored in Git. Their schemas, logical locations, provenance boundaries, and checksums are documented in `DATA_INVENTORY.md`, `docs/DATA_DESCRIPTION.md`, and `manifests/checksums/data_checksums.csv`. No claim is made that these research data are currently public or redistributable.

## Abaqus requirement

Only `fe_validation/` requires Abaqus. Set `MECHCUBE_ABAQUS_COMMAND` when `abaqus` is not on `PATH`. Normal tests and CI never install or invoke Abaqus.

## Citation

Citation metadata are provided in `CITATION.cff`. No DOI has been assigned.

## License

Licensing and redistribution review is pending. `LICENSE_PENDING.md` is a notice, not a software license.

