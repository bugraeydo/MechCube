"""Small, data-free tour of the library-backed MechCube pipeline.

This synthetic smoke example demonstrates the API; it does not reproduce or
replace any manuscript result.
"""

from __future__ import annotations

import numpy as np

from mechcube.models import ridge_pipeline
from mechcube.representations import (
    EMPRPairProjector,
    HDMRPairProjector,
    TrainingPCA,
    TrainingTucker,
    raw_features,
)


def main() -> None:
    rng = np.random.default_rng(42)
    fields = rng.normal(size=(28, 11, 10, 6))
    target = fields[:, :, :, 3].mean(axis=(1, 2)) + 0.05 * rng.normal(size=28)
    train, test = np.arange(20), np.arange(20, 28)

    train_raw = raw_features(fields[train])
    test_raw = raw_features(fields[test])
    pca = TrainingPCA(components=12).fit(train_raw)
    feature_sets = {
        "Raw": (train_raw, test_raw),
        "PCA/scikit-learn": (pca.transform(train_raw), pca.transform(test_raw)),
    }

    tucker = TrainingTucker((4, 5, 3)).fit(fields[train])
    feature_sets["Tucker/TensorLy"] = (
        tucker.transform(fields[train]),
        tucker.transform(fields[test]),
    )

    # Direct HDMRLib is intentionally selected here for maximum readability.
    # Paper-scale scripts select the separately tested vectorized equivalent.
    hdmr = HDMRPairProjector(component_backend="hdmrlib").fit(fields[train])
    empr = EMPRPairProjector(component_backend="hdmrlib").fit(fields[train])
    feature_sets["HDMR/HDMRLib"] = (
        hdmr.transform(fields[train]),
        hdmr.transform(fields[test]),
    )
    feature_sets["EMPR-DAS/HDMRLib"] = (
        empr.transform(fields[train]),
        empr.transform(fields[test]),
    )

    for name, (train_x, test_x) in feature_sets.items():
        model = ridge_pipeline(alpha=1.0).fit(train_x, target[train])
        mae = np.mean(np.abs(model.predict(test_x) - target[test]))
        print(f"{name:20s} features={train_x.shape[1]:3d} synthetic_MAE={mae:.4f}")


if __name__ == "__main__":
    main()
