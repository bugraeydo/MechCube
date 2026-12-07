# Results policy

`summary/` and `statistics/` contain small, immutable artifacts used to audit the frozen V4 values retained in the current JBSMSE manuscript. Historical fixture keys retain V4 numbering; see `../docs/REPRODUCIBILITY.md` for current numbering. `manuscript_regression_values.json` is a concise paper-value fixture, not a replacement prediction file.

Per-sample `.npz` predictions are excluded from normal Git. Their checksums and logical locations appear in `manifests/checksums/data_checksums.csv`. Restore them only from the original controlled experiment archive; do not generate substitute predictions when auditing published numbers.

New outputs should be written to `results/generated/`, which is ignored until deliberately reviewed.

