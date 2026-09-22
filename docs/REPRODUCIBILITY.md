# Reproducibility map

## Controlled invariants

Applied-load normalization precedes every representation: `G/sigma` and `K_I/sigma` are formed first, and physical predictions are recovered with `sigma * prediction_ratio`. All potentially leaking statistics and bases are training-only. See `EXPERIMENT_PROTOCOLS.md` and the exact audited sources in `scripts/controlled/`.

Library ownership and the direct-library versus paper-scale vectorized boundary
are documented in `LIBRARY_BACKENDS.md`. Backend equivalence values are stored in
`results/audits/library_backend_equivalence.json`.

## Paper-to-code map

| Paper result | Config | Script/source | Required input | Stored/generated output |
|---|---|---|---|---|
| Table 2 grouped benchmark | `configs/confirmatory_grouped_cv.json` | `scripts/run_grouped_cv.py`; `scripts/controlled/summarize_confirmatory_grouped_cv.py` | canonical manifest, two raw arrays, five split NPZs | `results/summary/confirmatory_grouped_cv_summary.json`; regression fixture |
| Table 3 FE validation | `configs/fe_validation.json` | `fe_validation/run_fixed_fe_campaign.py`; `analyze_fixed_fe_campaign.py` | Abaqus 2024 and case manifest | `fe_validation/results/*` |
| Table 4 low-data | `configs/low_data.json` | `scripts/run_low_data.py` | grouped split and external arrays | `results/summary/repeated_low_data_five_subset_seeds.json` |
| Table 5 held-out angle | `configs/angle_ood.json` | `scripts/run_angle_ood.py` | angle split and external arrays | `results/summary/four_method_compact_ridge_ood_angle.json` |
| Table 5 geometry OOD | `configs/geometry_ood.json` | `scripts/run_geometry_ood.py`; `scripts/controlled/summarize_geometry_logo.py` | six geometry split NPZs and external arrays | `results/summary/geometry_logo_six_fold_summary.json` |
| Table 6 tail metrics | grouped config | `scripts/controlled/analyze_grouped_predictions_and_residual.py` | excluded confirmatory prediction NPZs | `results/summary/grouped_tail_risk_residual_analysis.json` |
| Table 7 cost | grouped config | `scripts/controlled/benchmark_representation_efficiency.py` | external arrays and grouped split | `results/summary/representation_efficiency_benchmark.json` |
| Figure 5 grouped folds | grouped config | `figures/scripts/build_publication_figures.py` | stored grouped summary | `figures/publication/confirmatory_grouped_five_fold.png` |
| Figure 6 low data | low-data config | same | stored low-data summary | `figures/publication/repeated_low_data_five_seeds.png` |
| Figure 7 geometry OOD | geometry config | same | stored geometry summary | `figures/publication/six_fold_geometry_logo.png` |
| Figure 8 tensorization | tensorization config | `scripts/run_tensorization_ablation.py`; figure script | external arrays and grouped split | `results/summary/tensorization_shape_ablation.json`; publication PNG |

## Regression checks

`results/summary/manuscript_regression_values.json` records the exact values printed in V4. `tests/test_result_regression.py` checks the primary values without retraining. Representative checks include Raw-660 MAE 5.091, Tucker-240 MAE 5.075, the family-macro paired difference -0.015 with 95% CI [-0.077, 0.050], and FE contour-1 reference-to-fine median 0.027%.

Run:

```bash
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
pytest
```

## Data-dependent reruns

Large inputs and per-sample predictions are withheld from Git. Restore files according to `docs/DATA_DESCRIPTION.md` and verify them against `manifests/checksums/data_checksums.csv`. Do not substitute newly generated predictions when auditing the published values.
