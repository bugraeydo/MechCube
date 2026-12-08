# Data description

## Historical benchmark

The canonical Mode-I benchmark contains 122,339 aligned records across six strata: edge, hole, and internal cracks, each with and without supplementary holes. Metadata include geometry, hole state, angle, applied load, stored crack-length parameter, retained tip, four archived K_I contours, the contour-1 target, representation indices, and provenance fields.

Internal-crack records retain `LeftCircle` only. Their stored length parameter is half-length. The `11 x 10` tensor shape preserves a 110-location extraction sequence and does not establish physical adjacency.

## Repository data policy

Tracked: schema documentation, manifest validation report, family-level fold assignment, protocol configs, small result summaries/statistics, publication figures, and representative FE CSV/JSON summaries.

Excluded: the 160 MB canonical manifest containing local lineage paths; approximately 2 GB of combined tensor arrays; split NPZs and sample-level assignment CSVs; per-sample prediction NPZs; Abaqus ODB/input/job files; model checkpoints; caches; and separate polar datasets.

## Dataset v1.0 and local setup

Dataset: [Zenodo record](https://zenodo.org/records/24973363), DOI
[10.5281/zenodo.24973363](https://doi.org/10.5281/zenodo.24973363).
The record is distinct from the software archive and the private historical inventory.

Download the nine dataset files into a separate directory and follow the deposited
README and DATA_DICTIONARY. Verify the downloadable files using the deposited
SHA256SUMS.txt before making any local copies.

| Public filename | Shape / purpose | Historical filename or role |
|---|---|---|
| mechcube_raw_noholes.npy | 60,589 × 110 × 6 float64 | data_external/More_3cases_rawdata_combined.npy |
| mechcube_raw_holes.npy | 61,750 × 110 × 6 float64 | data_external/All_Holes_3cases_rawdata_combined.npy |
| mechcube_sif_labels.npy | 122,339 float64 targets | optional standalone labels; controlled readers use K1_target in manifest |
| mechcube_manifest.csv | 122,339 canonical rows | manifests/canonical_manifest.csv |
| mechcube_benchmark_splits.zip | 13 splits and six protocol files | extract and arrange as described below |
| README.md, DATA_DICTIONARY.md, PROVENANCE.md, SHA256SUMS.txt | documentation and integrity | retain alongside the downloaded dataset |

Place the verified downloads in `data_external/`, keeping their public filenames,
or set `MECHCUBE_DATA_ROOT` to their directory. The current controlled field readers
recognize the public filenames directly; the historical paths in the table are
fallbacks for existing local datasets. Avoid mixing different dataset versions.

Extract the split archive in a separate staging directory. Preserve filenames
and use the deposited README to identify paths. Current angle and geometry
wrappers expect these files:

```text
data_external/splits/ood_angle_extrapolation.npz
data_external/splits/geometry_logo/ood_geometry_<stratum>_seed42.npz
```

For low-data and tensorization scripts, place the verified
`grouped_load_family_seed42.npz` under `data_external/splits/low_data/` or
`data_external/splits/`. The historical repository-relative `splits/` path also works. The grouped wrapper accepts a
`--split` path to each of the five confirmatory NPZ files. Supply explicit
`--output` paths under `results/generated/` when supported; run experiments
that have fixed output paths in a disposable working checkout.

Validate the manifest:

```bash
python scripts/validate_manifest.py data_external/mechcube_manifest.csv
```

The historical checksum catalogue remains unchanged: its original private
manifest hash is not the hash of the sanitized public manifest. Use the
deposited checksums for the public files. Historical representation indices,
precomputed decomposition arrays and stored prediction vectors are not part of
the simplified dataset. They must not be substituted for fold-specific
training-only representations. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
