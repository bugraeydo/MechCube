# Manifests and splits

The complete canonical manifest is excluded because it is 160 MB and embeds historical local-path provenance. Its schema and validation report are tracked. `split_definitions/family_outer_fold_assignment.csv` is the compact family-level assignment for the five confirmatory folds; sample-level CSV/NPZ split artifacts are checksum-listed but excluded.

Use `scripts/prepare_manifest.py` to rebuild the canonical manifest from an authorized copy of the historical project data. Use `scripts/validate_manifest.py` for structural checks.

