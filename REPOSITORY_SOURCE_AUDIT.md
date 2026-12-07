# Repository source audit

Paths in the **Original source** column are relative to the original MechCube working roots. “Direct V4” means the file directly generated, summarized, or implemented a reported V4 result; “supporting” means it defines inputs/provenance or is a clean repository interface. Path configuration was adapted during migration. For readability, `run_four_method_compact_ridge.py` now delegates its unchanged batched HDMR/EMPR equations to the named functions in `src/mechcube/representations/`; equivalence to the original source and HDMRLib is covered by tests and `results/audits/library_backend_equivalence.json`.

## Controlled experiment and reporting sources

| Repository destination | Original source | Role | Direct V4 |
|---|---|---|---|
| `scripts/controlled/build_canonical_manifest.py` | `revision_experiments/scripts/build_canonical_manifest.py` | Primary manifest construction | Supporting provenance |
| `scripts/controlled/build_splits.py` | `revision_experiments/scripts/build_splits.py` | Grouped/IID/angle/geometry split construction | Supporting protocol |
| `scripts/controlled/build_confirmatory_grouped_cv_splits.py` | `revision_experiments/scripts/build_confirmatory_grouped_cv_splits.py` | Five confirmatory outer folds | Yes |
| `scripts/controlled/build_all_geometry_ood_splits.py` | `revision_experiments/scripts/build_all_geometry_ood_splits.py` | Six geometry-stratum folds | Yes |
| `scripts/controlled/run_shared_tucker_core_pareto.py` | `revision_experiments/scripts/run_shared_tucker_core_pareto.py` | Raw access, load normalization, Tucker/PCA bases, Ridge utilities | Yes; imported by controlled runs |
| `scripts/controlled/run_raw660_ridge.py` | `revision_experiments/scripts/run_raw660_ridge.py` | Raw-660 confirmatory predictions | Yes |
| `scripts/controlled/run_four_method_compact_ridge.py` | `revision_experiments/scripts/run_four_method_compact_ridge.py` | Tucker/HDMR/EMPR-DAS/PCA matched comparison; imports audited public batch functions | Yes |
| `scripts/controlled/run_raw_pca_baselines.py` | `revision_experiments/scripts/run_raw_pca_baselines.py` | Independent Raw/PCA audit implementation | Supporting cross-check |
| `scripts/controlled/run_parameter_baselines.py` | `revision_experiments/scripts/run_parameter_baselines.py` | Parameter-only polynomial Ridge | Yes |
| `scripts/controlled/run_repeated_low_data.py` | `revision_experiments/scripts/run_repeated_low_data.py` | Nested-family low-data experiment | Yes |
| `scripts/controlled/run_tensorization_shape_ablation.py` | `revision_experiments/scripts/run_tensorization_shape_ablation.py` | Shape/permutation sensitivity | Yes |
| `scripts/controlled/benchmark_representation_efficiency.py` | `revision_experiments/scripts/benchmark_representation_efficiency.py` | CPU/storage accounting | Yes |
| `scripts/controlled/summarize_confirmatory_grouped_cv.py` | `revision_experiments/scripts/summarize_confirmatory_grouped_cv.py` | Five-fold metrics/bootstrap summary | Yes |
| `scripts/controlled/summarize_geometry_logo.py` | `revision_experiments/scripts/summarize_geometry_logo.py` | Six-fold geometry summary | Yes |
| `scripts/controlled/summarize_parameter_control.py` | `revision_experiments/scripts/summarize_parameter_control.py` | Parameter baseline aggregation | Yes |
| `scripts/controlled/analyze_grouped_predictions_and_residual.py` | `revision_experiments/scripts/analyze_grouped_predictions_and_residual.py` | Tail metrics and worst cases | Yes |
| `scripts/controlled/analyze_confirmatory_safety_subgroups.py` | `revision_experiments/scripts/analyze_confirmatory_safety_subgroups.py` | Physical/subgroup diagnostic | Supporting V4 audit |
| `scripts/controlled/build_additional_experiment_report.py` | `revision_experiments/scripts/build_additional_experiment_report.py` | Final tables and figures | Yes |
| `scripts/controlled/physics_target_override.py` | `revision_experiments/scripts/physics_target_override.py` | Optional alternate-target audit hook | No; retained dependency, contour-1 remains active |
| `figures/scripts/build_publication_figures.py` | `revision_experiments/scripts/build_additional_experiment_report.py` | Publication figure reproduction snapshot | Yes |
| `scripts/controlled/__init__.py` | New migration file | Marks audited scripts as an importable namespace | No |

## FE validation sources

| Repository destination | Original source | Role | Direct V4 |
|---|---|---|---|
| `fe_validation/abaqus/build_corrected_parametric_case.py` | `revision_experiments/abaqus_validation/build_corrected_parametric_case.py` | Controlled six-stratum CPS8R model/input generation | Yes |
| `fe_validation/extraction/extract_odb_histories.py` | `revision_experiments/abaqus_validation/inspect_outlier_odb.py` | ODB mesh, contour, J, and K extraction | Yes |
| `fe_validation/run_fixed_fe_campaign.py` | `revision_experiments/final_scientific_validation_v4/run_fixed_fe_campaign.py` | 18-case x 3-mesh orchestration | Yes |
| `fe_validation/run_worst_case_fe.py` | `revision_experiments/final_scientific_validation_v4/run_worst_case_fe.py` | Three-mesh historical worst-case rerun | Yes |
| `fe_validation/analyze_fixed_fe_campaign.py` | `revision_experiments/final_scientific_validation_v4/analyze_fixed_fe_campaign.py` | Mesh/contour/internal-tip analysis | Yes |
| `fe_validation/abaqus/legacy_generators/edge_crack_cases/parameterized_edge_angled_crack_analysis.py` | `run_simulation_and_process/final-version/MAIN_DATASET/Three_cases/edge_crack_cases/...` | NoHoles_EC geometry source | Yes; imported by controlled builder |
| `fe_validation/abaqus/legacy_generators/hole_crack_cases/parameterized_hole_crack_analysis.py` | `.../Three_cases/hole_crack_cases/...` | NoHoles_HC geometry source | Yes |
| `fe_validation/abaqus/legacy_generators/internal_crack_cases/parameterized_internal_angled_crack_analysis.py` | `.../Three_cases/internal_crack_cases/...` | NoHoles_IC geometry source | Yes |
| `fe_validation/abaqus/legacy_generators/edge_crack_cases_with_holes/holes_parameterized_edge_angled_crack_analysis_with_random_holes.py` | `.../Three_cases/edge_crack_cases_with_holes/...` | Holes_EC geometry source | Yes |
| `fe_validation/abaqus/legacy_generators/hole_crack_cases_with_holes/parameterized_hole_crack_with_holes_analysis.py` | `.../Three_cases/hole_crack_cases_with_holes/...` | Holes_HC geometry source | Yes |
| `fe_validation/abaqus/legacy_generators/internal_crack_cases_holes/parameterized_internal_angled_crack_analysis_holes.py` | `.../Three_cases/internal_crack_cases_holes/...` | Holes_IC geometry source | Yes |

## Historical sources retained only for provenance

| Repository destination | Original source | Role | Direct V4 |
|---|---|---|---|
| `legacy/cnn/Training_code.py` | workspace root `Training_code.py` | Historical CNN training | No |
| `legacy/cp/cp-organized.py` | `final-version/codes/codes/cp-organized.py` | Historical fixed-rank CP (`R=15`) | No |
| `legacy/historical_preprocessing/raw-preprocess.py` | `final-version/codes/codes/raw-preprocess.py` | Historical Raw organizer | No |
| `legacy/historical_preprocessing/tucker-organized.py` | `final-version/codes/codes/tucker-organized.py` | Historical Tucker organizer | No |
| `legacy/historical_preprocessing/hdmr-organized.py` | `final-version/codes/codes/hdmr-organized.py` | Historical HDMR organizer | No |
| `legacy/historical_preprocessing/empr-organized.py` | `final-version/codes/codes/empr-organized.py` | Historical normalized-ones-support EMPR | No |

## Repository-native interfaces, package modules, and tests

The following are new migration/reproducibility code. Their scientific formulas are factored from the audited controlled sources above; they did not generate V4 values and do not replace the source snapshots.

| Files | Original source basis | Role | Direct V4 |
|---|---|---|---|
| `scripts/prepare_manifest.py`, `run_grouped_cv.py`, `run_low_data.py`, `run_tensorization_ablation.py` | Delegation to matching `scripts/controlled/*` files | Stable entry points | No |
| `scripts/run_angle_ood.py`, `run_geometry_ood.py` | `run_four_method_compact_ridge.py` plus frozen split definitions | Configurable OOD entry points | No |
| `scripts/validate_manifest.py` | Canonical schema and validation report | Lightweight structural validation | No |
| `scripts/reproduce_tables.py`, `reproduce_figures.py` | V4 summaries and publication figures | No-training audit/reproduction | No |
| `src/mechcube/preprocessing/*.py` | `run_shared_tucker_core_pareto.py` and split builders | Load normalization, extraction-order tensorization, leakage checks | No |
| `src/mechcube/representations/raw.py`, `tucker.py`, `pca.py` | `run_shared_tucker_core_pareto.py`; TensorLy 0.9.0; scikit-learn PCA | Readable controlled representation utilities | No |
| `src/mechcube/representations/hdmr.py`, `empr.py` | `run_four_method_compact_ridge.py`; HDMRLib distribution 1.0.0 | Direct library references plus audited batched 28+212 construction | No |
| `src/mechcube/models/ridge.py` | Controlled scikit-learn Ridge calls | Minimal matched-predictor helper | No |
| `examples/minimal_pipeline.py` | Public APIs above | Synthetic, data-free smoke example | No |
| `src/mechcube/metrics/aggregation.py` | Confirmatory summary and Table 2 aggregation audit | Sample/family metrics | No |
| package `__init__.py` files | New migration files | Namespace/version metadata | No |
| `tests/test_preprocessing.py`, `test_tucker.py`, `test_hdmr.py`, `test_empr.py`, `test_pca.py`, `test_models.py`, `test_metrics.py` | Controlled formulas, library equivalence, and protocol invariants | Unit tests | No |
| `tests/test_result_regression.py` | V4 Tables 2--7 and Figure 8 | Published-value drift protection | No |
| `tests/test_abaqus_optional.py` | FE environment requirement | CI-safe Abaqus skip check | No |

## Explicitly excluded source families

- `top_tier_revision/manuscript_new/**` and all separate polar/mixed-mode manuscript, figure and supplement packages.
- Polar, mixed-mode, factorial-polar, mesh-transfer, DIC, sparse-field, and completion scripts/results.
- `final_reviewer_closure_v1/**`, `reviewer_proof_robustness_v1/**`, and unrelated `agentic-cad-siad-demo/**`.
- Exploratory neural architectures and superseded physics-clean branches not used in the V4 reported tables.
