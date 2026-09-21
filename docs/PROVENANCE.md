# Provenance

The repository was assembled from the first MechCube/EAAI working tree, the frozen V4 manuscript evidence, and `revision_experiments/final_scientific_validation_v4`. `REPOSITORY_SOURCE_AUDIT.md` maps every migrated source to its original path and role.

Scientific algorithms in `scripts/controlled/` are audited source migrations. Only path configuration was changed: external arrays use `MECHCUBE_DATA_ROOT`, and Abaqus uses `MECHCUBE_ABAQUS_COMMAND`. Controlled representation definitions and stored numerical outputs were not changed.

Excluded evidence includes `top_tier_revision/manuscript_new/**`, Paper B figures/supplements/packages, polar and mixed-mode benchmarks, reviewer-closure projects, sparse-field/completion/DIC studies, and unrelated CAD work.

Historical CNN, CP, and preprocessing scripts are retained only under `legacy/`; they do not support the controlled V4 ranking. The controlled EMPR-DAS implementation is in `scripts/controlled/run_four_method_compact_ridge.py` and `src/mechcube/representations/empr.py`.

