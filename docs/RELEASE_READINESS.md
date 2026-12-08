# Research artifact readiness

MechCube: Tensor-Decomposed Representations of Finite-Element Crack-Tip Fields for Stress Intensity Factor Prediction.

## Research scope and integrity

- 122,339 aligned samples across six geometry–hole-state strata; Mode-I targets.
- Controlled Raw, Tucker, HDMR, EMPR-DAS and PCA representations, with a parameter-only control.
- Load-family grouping and training-only preprocessing protect against information leakage.
- The four stored result figures have recorded SHA-256 digests in `figures/publication/figure_checksums.json`.
- The benchmark-report mapping is documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
- The September 2026 audit reported nine non-Abaqus tests passed and one deselected. This is historical evidence, not a new test run. Stored numerical fixtures are not a substitute for a full rerun.

## Availability

The repository remains private. The authors report publication of dataset v1.0 at [10.5281/zenodo.24973363](https://doi.org/10.5281/zenodo.24973363). Independent anonymous access verification remains pending in this review. No software DOI is assigned. Large benchmark artifacts are external to Git; see [DATA_DESCRIPTION.md](DATA_DESCRIPTION.md).

## Release checklist

- [ ] Obtain author and institutional approvals, where applicable.
- [ ] Confirm software and data licenses and third-party redistribution rights.
- [ ] Review the current tree and full Git history for sensitive or unrelated material.
- [x] Stage the external dataset (author-reported verification).
- [ ] Independently verify anonymous access and deposited file integrity.
- [ ] Verify row order, index alignment, split isolation and numerical reproducibility.
- [ ] Run CI on the release candidate and record full-data experiment results separately.
- [x] Apply the author-side validated synthetic example patch; CI verification is separate.
- [x] Document the author-reported HDMR numerical sensitivity (95/96 compact and 98/100 low-data original-protocol comparisons within tolerance).
- [ ] Freeze a reviewed commit and create a versioned software archive.
- [ ] Publish approved archival records and verify their identifiers and access.
- [ ] Update citation metadata and research availability statements with actual identifiers.

See [PUBLIC_RELEASE_PLAN.md](../PUBLIC_RELEASE_PLAN.md) for the release gates.
