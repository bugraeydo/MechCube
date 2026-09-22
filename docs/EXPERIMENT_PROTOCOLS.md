# Experiment protocols

## Non-negotiable normalization order

For sample `i`, applied-load normalization is performed first:

```text
G_i^(sigma) = G_i / sigma_i
y_i^(sigma) = K_I,i / sigma_i
K_I_hat,i   = sigma_i * y_i_hat^(sigma)
```

`G_i^(sigma)` is the input to Raw vectorization, Tucker fitting, HDMR construction, EMPR-DAS support calculation, and PCA fitting. Computing EMPR on an unnormalized field and dividing its components afterward is not equivalent and is not the controlled protocol.

## Training-only rule

The following are fitted using outer-training/development samples only: channel and component means/standard deviations; Tucker mode covariances and bases; PCA mean and basis; HDMR/EMPR pair-branch bases and coordinate allocation; Ridge feature scaling; and Ridge regularization selection. Test samples are transformed only after these objects are fixed.

## Representations

| Name | Definition |
|---|---|
| Raw-660 | Flatten load-normalized `11 x 10 x 6` tensor. |
| Tucker-120 | Training HOSVD core at rank `(4,10,3)`. |
| Tucker-240 | Training HOSVD core at rank `(8,10,3)`. |
| HDMR-240 | Uniform-average/ones-support order-2 components; 28 main + 212 branch PCA coordinates. |
| EMPR-DAS-240 | Per-sample DAS supports on `Raw/load`; 28 main + 212 branch PCA coordinates. |
| PCA-240 | Training-only PCA on the same normalized 660 values. |
| Parameter-only | Fixed physical-parameter encoding, degree-3 polynomial expansion, training-only scaling, Ridge. |

The controlled EMPR path is distinct from the historical normalized-ones-support CNN path under `legacy/`.

The readable API evaluates HDMR and EMPR through HDMRLib distribution 1.0.0,
projects Tucker cores with TensorLy 0.9.0, and uses scikit-learn for PCA and
Ridge. The controlled large-array snapshots use algebraically equivalent batched
operations; see `LIBRARY_BACKENDS.md` and the numerical audit record.

## Evaluation protocols

- **Grouped confirmatory:** five deterministic outer folds at load-family level; a grouped validation subset selects Ridge alpha.
- **Low data:** nested 5%, 10%, 25%, 50%, and 100% training-family subsets; five subset seeds except the unique 100% fit.
- **Angle OOD:** one prescribed angle-extrapolation split.
- **Geometry OOD:** six leave-one-geometry-hole-state-stratum-out folds; report the equal-weight mean of fold-specific sample-weighted MAEs.
- **Tensorization sensitivity:** compare extraction-order reshapes and a fixed random permutation; do not interpret the result as physical adjacency validation.

## Metric aggregation

The Table 2 sample-weighted MAE is the mean of five fold-level sample MAEs. Its family-macro column first averages absolute error within each held-out load family, then averages families in each fold, then averages folds. The paired Tucker-240 minus Raw-660 contrast is a load-family-level contrast with hierarchical resampling.
