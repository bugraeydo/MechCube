# Changelog

## 1.0.0 - First public version (release tag pending)

- Added the MIT software license and clarified the project and dataset links in the README.

- Applied the author-provided deterministic synthetic demonstration patch with load normalization and rank-limited pair features; added the example to CI. Benchmark algorithms and numerical fixtures are unchanged.

- Added public dataset filename resolution with historical fallback and path-resolution tests; no numerical algorithms or frozen results changed.
- Removed superseded private setup and audit reports from the current tree; prior commits retain provenance and require history review before public release.

- Added the dataset v1.0 DOI and setup instructions for the simplified nine-file deposit; preserved historical runner filenames and original checksum provenance.

- Aligned research documentation and rendered table headings with the current benchmark report; preserved legacy fixture keys and numerical values.
- Added an explicit release-readiness checklist and a proposed Zenodo dataset packaging/verification plan.
- Clarified private-review status and the distinction between stored evidence checks and full reruns.

- Made HDMRLib 1.0.0, TensorLy 0.9.0, and scikit-learn explicit dependencies.
- Added direct HDMRLib reference backends and tests against the paper-scale vectorized HDMR/EMPR equations.
- Removed duplicate HDMR/EMPR equations from the controlled runner; it now imports the named audited batch functions.
- Routed the readable Tucker projection through TensorLy and PCA/Ridge through scikit-learn.
- Added a compact synthetic example and a library/provenance map.

## 0.1.0 - Private review release

- Preserved the controlled Raw, Tucker, HDMR, EMPR-DAS, PCA, and parameter-only comparison sources.
- Added five-fold load-family-grouped, held-out-angle, six-stratum geometry-OOD, low-data, tensorization, and representation-cost protocols.
- Added the 54-run representative Abaqus validation scripts and lightweight final summaries.
- Added paper-to-code documentation, external-data checksums, publication figures, and manuscript-value regression tests.
- Isolated historical CNN, fixed-rank CP, and legacy preprocessing code.
