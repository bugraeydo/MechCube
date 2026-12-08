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

The repository is public (verified via GitHub API on 2026-12-08). Version 1.0.0 is prepared; the release tag and software archive are pending. Dataset v1.0 is published at [10.5281/zenodo.24973363](https://doi.org/10.5281/zenodo.24973363); the public Zenodo record and its nine-file listing were verified anonymously on 2026-12-08. The software is covered by the [MIT License](../LICENSE). No software DOI is assigned. Large benchmark artifacts are external to Git; see [DATA_DESCRIPTION.md](DATA_DESCRIPTION.md).

## Release checklist

- [ ] Obtain author and institutional approvals, where applicable.
- [x] Add the MIT software license.
- [ ] Confirm third-party redistribution rights before making the repository public.
- [ ] Review the current tree and full Git history for sensitive or unrelated material.
- [x] Stage the external dataset (author-reported verification).
- [x] Verify anonymous access to the dataset record and file listing.
- [ ] Independently verify checksums of files downloaded from the public record.
- [ ] Verify row order, index alignment, split isolation and numerical reproducibility.
- [x] Run maintained CI commands locally against the current code: Ruff, 17 non-Abaqus tests, and the synthetic example.
- [ ] Verify hosted CI for the final release commit.
- [x] Apply the author-side validated synthetic example patch; CI verification is separate.
- [x] Document the author-reported HDMR numerical sensitivity (95/96 compact and 98/100 low-data original-protocol comparisons within tolerance).
- [ ] Freeze a reviewed commit and create a versioned software archive.
- [ ] Publish approved archival records and verify their identifiers and access.
- [ ] Update citation metadata and research availability statements with actual identifiers.

See [PUBLIC_RELEASE_PLAN.md](../PUBLIC_RELEASE_PLAN.md) for the release gates.
