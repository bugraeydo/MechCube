# Library backends

The readable API in `src/mechcube/` exposes the scientific libraries directly. The
paper-scale scripts keep only the few vectorized operations needed to process
122,339 tensors efficiently.

| Method | Reference implementation | Paper configuration | Large-array path |
|---|---|---|---|
| HDMR | HDMRLib distribution 1.0.0 `HDMR` | order 2, average weights, ones supports | audited batched NumPy equivalent |
| EMPR-DAS | HDMRLib distribution 1.0.0 `EMPR` | order 2, DAS supports, load-normalized input | audited batched NumPy equivalent |
| Tucker | TensorLy 0.9.0 tensor algebra | one training-only shared HOSVD basis | batched mode projection |
| PCA | scikit-learn `PCA` | training-only flat negative control | covariance/eigensystem form in controlled scripts |
| Predictor | scikit-learn `Ridge` | same predictor and alpha-selection protocol for each representation | direct library call |
| Historical CNN | PyTorch | historical only | isolated under `legacy/cnn/` |

## Why both direct and vectorized HDMR/EMPR paths exist

`hdmr_components(..., backend="hdmrlib")` and
`empr_components(..., backend="hdmrlib")` construct the components through
HDMRLib itself. These are the default public functions and the easiest definitions
to inspect.

The explicit `*_vectorized` functions evaluate the same equations over a batch.
They are not alternative decompositions. In the first-paper audit, the maximum
absolute differences from the experiment checkout were `2.842170943040401e-14` for HDMR and
`1.6930901125533637e-15` for EMPR-DAS. The compact machine-readable record is
`results/audits/library_backend_equivalence.json`; the source reports remain in the
first-paper `revision_experiments` working tree.

The experiment checkout has a version-label mismatch: its project metadata says
`1.0.0`, while `hdmrlib.__version__` reports `0.1.2`. Its NumPy backend is
byte-for-byte identical to the PyPI 1.0.0 wheel. PyPI 0.1.2 contains an older
weighted-subtraction implementation and is therefore deliberately not used.

## Tucker boundary

The controlled Tucker representation is a shared-basis, training-only HOSVD. The
bases therefore come from training mode covariances rather than an independent
per-sample `tensorly.decomposition.tucker` fit. TensorLy performs the mode
projections in the readable API. The frozen large-array scripts retain an
equivalent optimized contraction so their provenance remains explicit.

## Historical code

Files under `legacy/` document earlier experiments. They are not imported by the
controlled pipeline and are not evidence for the primary ranking.
