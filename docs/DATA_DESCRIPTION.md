# Data description

## Historical benchmark

The canonical first-paper benchmark contains 122,339 aligned records across six strata: edge, hole, and internal cracks, each with and without supplementary holes. Metadata include geometry, hole state, angle, applied load, stored crack-length parameter, retained tip, four archived K_I contours, the contour-1 target, representation indices, and provenance fields.

Internal-crack records retain `LeftCircle` only. Their stored length parameter is half-length. The `11 x 10` tensor shape preserves a 110-location extraction sequence and does not establish physical adjacency.

## Repository data policy

Tracked: schema documentation, manifest validation report, family-level fold assignment, protocol configs, small result summaries/statistics, publication figures, and representative FE CSV/JSON summaries.

Excluded: the 160 MB canonical manifest containing local lineage paths; approximately 2 GB of combined tensor arrays; split NPZs and sample-level assignment CSVs; per-sample prediction NPZs; Abaqus ODB/input/job files; model checkpoints; caches; and Paper B/polar datasets.

## Expected external layout

By default, controlled scripts read:

```text
data_external/
  canonical_manifest.csv
  More_3cases_rawdata_combined.npy
  All_Holes_3cases_rawdata_combined.npy
  splits/
    confirmatory_grouped_cv/*.npz
    geometry_logo/*.npz
    ood_angle_extrapolation.npz
```

Set `MECHCUBE_DATA_ROOT` to the folder containing the two raw arrays when using another location. The audited controlled scripts expect `manifests/canonical_manifest.csv`; use a local symlink/copy from `data_external/` or adapt that path explicitly in a private working branch.

The repository does not assert that the excluded data are publicly available or legally redistributable. A future archival deposit requires institutional review.


## Prospective data deposit

See [ZENODO_DATASET_PLAN.md](ZENODO_DATASET_PLAN.md) for the proposed archival layout, checksums, sanitization and rerun gates. No deposit has been created. The canonical row order and raw-index mapping must remain unchanged in any releasable manifest.
