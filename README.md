<p align="center">
  <img src="docs/assets/mechcube-logo.svg" alt="MechCube logo" width="320">
</p>

<h1 align="center">MechCube</h1>

<p align="center"><strong>Structured tensor representations for finite-element crack-tip fields.</strong></p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24973363"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24973363.svg" alt="Dataset DOI: 10.5281/zenodo.24973363"></a>
</p>

<p align="center"><a href="https://doi.org/10.5281/zenodo.24973363">MechCube Dataset v1.0 on Zenodo</a></p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24982080"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24982080.svg" alt="Software DOI: 10.5281/zenodo.24982080"></a>
</p>

<p align="center"><a href="https://doi.org/10.5281/zenodo.24982080">MechCube Software v1.0.0 on Zenodo</a></p>

MechCube is a research software and benchmark framework for compact
representations of multichannel finite-element fields and data-driven Mode-I
stress intensity factor prediction. It combines controlled representation
comparisons, grouped evaluation protocols, and representative finite-element
verification to study compactness, data scarcity, and generalization.

Authors: Bugra Eyidogan, Suha Tuna, and Mesut Kirca (Istanbul Technical University).

## Benchmark and headline results

The archived benchmark contains 122,339 aligned samples from six geometry–hole-state
strata. Each field has 110 extraction-order locations and six stress–strain channels.
With a common Ridge predictor, the five-fold grouped sample-weighted MAE is
5.091 for Raw-660 and 5.075 for Tucker-240 (MPa sqrt(mm)). Tucker reduces the
per-sample predictor dimension by 63.6%; the paired family-macro difference is
−0.015 (95% CI [−0.077, 0.050]), not a formal equivalence result.
The parameter-only control performs best for grouped interpolation; the
representation ranking depends on the transfer and data-scarcity regime.

See the [reproducibility guide](docs/REPRODUCIBILITY.md) and the
[dataset setup guide](docs/DATA_DESCRIPTION.md).

The central pipeline is:

`FE field -> divide field and K_I by load -> build representation -> Ridge -> restore physical units`

## What is implemented by which library?

| Part | Library used | Role in this repository |
|---|---|---|
| HDMR | HDMRLib 1.0.0 | canonical order-2 HDMR definition |
| EMPR-DAS | HDMRLib 1.0.0 | canonical order-2 EMPR with sample-adaptive DAS supports |
| Tucker | TensorLy 0.9.0 | tensor mode projections using a shared training-only HOSVD basis |
| PCA | scikit-learn | unstructured negative control |
| Prediction | scikit-learn `Ridge` | matched predictor for every primary representation |
| Historical CNN | PyTorch | legacy experiment only; not in the controlled ranking |

HDMRLib is the scientific reference. The full 122,339-sample runs use visibly
named, batched NumPy equivalents because one Python decomposition object per
sample is much slower. Tests compare both paths, and the recorded maximum
differences are approximately `2.84e-14` (HDMR) and `1.69e-15` (EMPR-DAS). See
[`docs/LIBRARY_BACKENDS.md`](docs/LIBRARY_BACKENDS.md) for the exact boundary.

## Install and run the small example

```bash
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -e ".[test]"
python examples/minimal_pipeline.py
pytest
```

The example creates synthetic `11 x 10 x 6` fields and runs direct HDMRLib,
TensorLy, scikit-learn PCA, and scikit-learn Ridge calls. It is an API smoke test,
not a manuscript result.

## Benchmark representations

- **Raw-660:** all 110 extraction-order locations and six channels.
- **Tucker-120/240:** one shared HOSVD basis fitted only on training tensors.
- **HDMR-240:** 28 main-effect entries plus 212 training-only pair coordinates.
- **EMPR-DAS-240:** sample-adaptive DAS supports with the same 28+212 policy.
- **PCA-240:** matched unstructured negative control.
- **Parameter-only:** degree-3 polynomial Ridge control.

The `11 x 10` organization preserves extraction order; it is not presented as a
verified physical node grid.

## Repository map

- `src/mechcube/` — small, readable, library-backed API.
- `examples/minimal_pipeline.py` — data-free end-to-end example.
- `scripts/controlled/` — audited paper-scale source snapshots and optimized batch paths.
- `configs/` — locked grouped, low-data, OOD, tensorization, and FE protocols.
- `results/` — compact summaries and regression fixtures, not large predictions.
- `figures/` — publication figures and generation provenance.
- `fe_validation/` — separate Abaqus model/extraction/validation workflow.
- `legacy/` — historical provenance only, not required for the current benchmark.
- `docs/` — data, provenance, backend, protocol, and reproducibility details.

## Reproduce stored benchmark evidence

No training is required to render selected stored table values, calculate
checksums of the existing result figures, and check the locked numerical fixtures.
These are evidence checks, not full numerical reproduction:

```bash
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
pytest tests/test_result_regression.py
```

## Dataset access

**MechCube Dataset v1.0:** [10.5281/zenodo.24973363](https://doi.org/10.5281/zenodo.24973363) · [Zenodo record](https://zenodo.org/records/24973363)

The dataset record contains the two original raw field arrays, aligned Mode-I labels,
a sanitized manifest, benchmark splits and protocols, documentation, and checksums.
Controlled Tucker, HDMR, EMPR-DAS and PCA features are fitted from the raw fields
using training-only data; historical precomputed representations are not included.
Follow the [dataset setup guide](docs/DATA_DESCRIPTION.md). The main controlled
runners support the public filenames directly and retain historical filename compatibility. The dataset record is distinct from
the software and its archived numerical evidence.
The experiment-to-code map is [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
See also [numerical reproducibility notes](docs/NUMERICAL_REPRODUCIBILITY.md).

## Scientific safeguards

- Load families remain intact across splits.
- Field/target load normalization precedes representation fitting.
- Means, scales and decomposition bases are fitted on training data; Ridge penalties are selected on validation data.
- Every representation uses the same Ridge prediction protocol.
- The 54-run Abaqus campaign is representative validation, not full-corpus convergence proof.

## Data, Abaqus, and licensing

Large arrays, per-sample predictions, checkpoints, and Abaqus ODBs are excluded
from Git. Only `fe_validation/` requires a separately licensed Abaqus/Standard
2024 installation. Citation metadata are in `CITATION.cff`. The software is
licensed under the [MIT License](LICENSE), and the Zenodo dataset carries CC BY 4.0.
Cite the [MechCube v1.0.0 software](https://doi.org/10.5281/zenodo.24982080)
and the [MechCube dataset](https://doi.org/10.5281/zenodo.24973363) separately.
