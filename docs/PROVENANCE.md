# Provenance

The repository was assembled from the MechCube Mode-I working tree, the frozen V4 manuscript evidence, and `revision_experiments/final_scientific_validation_v4`. `REPOSITORY_SOURCE_AUDIT.md` maps every migrated source to its original path and role.

Scientific algorithms in `scripts/controlled/` are audited source migrations. Their optimized NumPy contractions preserve the first-paper calculations; the clearer public API under `src/mechcube/` exposes HDMRLib, TensorLy, and scikit-learn directly. The relationship and numerical equivalence evidence are documented in `docs/LIBRARY_BACKENDS.md`.

Excluded evidence includes `top_tier_revision/manuscript_new/**`, separate research figures/supplements/packages, polar and mixed-mode benchmarks, reviewer-closure projects, sparse-field/completion/DIC studies, and unrelated CAD work.

Historical CNN, CP, and preprocessing scripts are retained only under `legacy/`; they do not support the controlled V4 ranking. The controlled EMPR-DAS definition uses the HDMRLib source corresponding to distribution 1.0.0 with DAS supports; its paper-scale vectorization is in `scripts/controlled/run_four_method_compact_ridge.py` and its direct/library-backed interface is in `src/mechcube/representations/empr.py`. The checkout's stale internal `__version__ = "0.1.2"` is recorded, not silently treated as the older PyPI 0.1.2 implementation.

## Research artifact alignment

V4 is the historical provenance identifier for the frozen numerical evidence and experiment source snapshots. These artifacts are preserved independently of publication venue. See `REPRODUCIBILITY.md` for the current benchmark-report numbering.
