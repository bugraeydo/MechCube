# Numerical reproducibility

The author-side December 2026 audit reports that the original raw arrays and
standalone targets matched their catalogue checksums and all 13 splits passed
alignment and load-family isolation. These are data-integrity checks.

The reported refits are distinct from stored prediction checks:

- Raw-660 and parameter-only fits agreed on all 12 evaluated splits.
- Compact fits: 95 of 96 prediction-vector comparisons agreed at the original tolerance.
- Tensorization fits: all ten comparisons agreed.
- Low-data: all 100 refits and bootstrap aggregation completed; 98 of 100
  original-batch comparisons agreed at the original tolerance.

The HDMR-240 NoHoles_HC holdout RMSE was 6.74651952 versus 6.74731300 frozen
(MPa sqrt(mm)); absolute difference 0.00079348 exceeds the original absolute
tolerance of 0.000500001. Diagnostic changes to batch size altered retained
near-null pair directions and brought this and two low-data discrepancies
within tolerance. These diagnostic runs do not convert the original-protocol
failures into passes. Aggregate metric agreement does not imply identical
per-sample predictions.

The author-side audit also reported numerical instability in the original
synthetic example. The author-provided example-only patch replaces that toy
problem with deterministic load-scaled synthetic fields (72 training and 24
test samples) and 24 retained pair coordinates. It was validated in the
isolated author-side checkout and is included in `examples/minimal_pipeline.py`.
Its errors have no physical interpretation and are not benchmark results. The controlled numerical algorithms and stored results are
unchanged. Full exact numerical reproducibility is not claimed.

These findings summarize the author-reported audit; detailed environment and
diagnostic artifacts should be archived with the reviewed software release.
