# Historical dataset release plan

This document preserves the original planning assumptions; it is not the final deposit inventory. The authors report publication of the simplified nine-file dataset v1.0 at [10.5281/zenodo.24973363](https://doi.org/10.5281/zenodo.24973363). For the current public filenames and runner setup, see [DATA_DESCRIPTION.md](DATA_DESCRIPTION.md). The proposal below has been superseded for the dataset contents.

## Record metadata draft

Title: MechCube: Finite-Element Crack-Tip Fields and Stress Intensity Factors — Mode-I Benchmark
Resource type: Dataset
Creators: Bugra Eyidogan, Suha Tuna, Mesut Kirca (confirm dataset authorship/order before release)
Affiliation: Istanbul Technical University (confirm creator metadata)
Version: 1.0 (proposed)
License: CC BY 4.0 (candidate only, pending approval)
Keywords: finite element method; fracture mechanics; stress intensity factor; tensor representation; scientific machine learning; benchmark.

Description: Archived, aligned Mode-I crack-tip benchmark with 122,339 samples across six geometry–hole-state strata. Each sample contains 110 extraction-order locations and six stress–strain channels, with geometry/load metadata and contour-1 K_I targets. The archive supports controlled Raw, Tucker, HDMR, EMPR-DAS and PCA comparisons using grouped splits and Ridge prediction. Historical mesh/generator/ROI provenance is incomplete; the tensor layout does not establish physical adjacency. The separate representative FE campaign does not establish global mesh convergence. No independent external-validation corpus is claimed.

## Proposed contents and local staging

Use the original files listed in `manifests/checksums/data_checksums.csv` and inspect their actual contents locally. Never manufacture replacement observations.

```text
MechCube-dataset-v1/
  README.md
  DATA_DICTIONARY.md
  SHA256SUMS
  manifests/canonical_manifest.csv
  raw/More_3cases_rawdata_combined.npy
  raw/All_Holes_3cases_rawdata_combined.npy
  splits/confirmatory_grouped_cv/*.npz
  splits/geometry_logo/*.npz
  splits/ood_angle_extrapolation.npz
  predictions/confirmatory_grouped_cv/*.npz
  predictions/repeated_low_data_five_subset_seeds.npz
```

Include other original split/prediction artifacts needed for the low-data, tensorization and geometry-transfer analyses after identifying them locally; the catalog is not proof that all artifacts are present. Include authorized labels only if needed beyond the canonical manifest. Historical decomposition arrays, ODBs, checkpoints and unrelated polar/mixed-mode data are not part of the minimum archive. Include additional FE inputs or summaries only after redistribution review.

For the current runner, place the sanitized manifest at repository-relative `manifests/canonical_manifest.csv`; set MECHCUBE_DATA_ROOT to the directory containing the two raw NPY files. Follow the individual runner arguments/configs for split files. The archive layout is proposed, not automatically consumed by every script.

## Integrity and privacy checks

1. Compare original local file hashes and byte sizes with the tracked catalog. Investigate discrepancies; do not overwrite the historical catalog.
2. Sanitize a copy of the canonical manifest, removing private path fields only after inspecting all controlled readers. Retain sample_id, load_family_id, case/geometry metadata, raw_source_group, raw_index, labels and all fields required by reruns. Preserve row order, IDs, raw index mapping, load and targets. Inspect IDs, metadata and NPZ content for embedded private paths or sensitive data.
3. Verify 122,339 rows and unique sample IDs, positive finite loads, valid target values, and raw array shapes and index bounds. Check that no-hole and hole source groups and offset logic match CanonicalRaw. Run scripts/validate_manifest.py on the released manifest.
4. Verify original grouped split assignments, disjoint load families, test coverage, and all prescribed held-out strata/angles. Confirm that the sanitized manifest produces identical input selection and outputs.
5. Re-run stored-evidence checks and the full controlled experiments as feasible; record discrepancies and software versions. Do not confuse a stored-value check with full reproduction.
6. Write new SHA-256 checksums for every released file. A sanitized manifest is a new artifact and cannot retain the original byte hash. Keep the original provenance privately.
7. Review licenses, authorship, third-party rights and public access with the authors before upload. Do not deposit unpublished unrelated research.

## Release and manuscript integration

After approval, publish a versioned dataset record and a separate software archive linked to a reviewed Git commit. Use actual, resolving, version-specific DOI links in the manuscript and citations. No public URL, DOI, license approval or successful archive validation is asserted by this plan.
