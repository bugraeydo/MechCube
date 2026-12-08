"""Deterministic API demonstration using synthetic, load-scaled tensor fields.

The toy signal illustrates the decomposition and prediction workflow. Its errors
have no physical interpretation and are independent of the MechCube benchmark.
"""

from __future__ import annotations

import numpy as np

from mechcube.models import ridge_pipeline
from mechcube.preprocessing import inverse_load_normalize, load_normalize
from mechcube.representations import (
    EMPRPairProjector,
    HDMRPairProjector,
    TrainingPCA,
    TrainingTucker,
    raw_features,
)


def main() -> None:
    rng = np.random.default_rng(42)
    sample_count = 96
    row = np.linspace(-1.0, 1.0, 11)[None, :, None, None]
    column = np.linspace(-1.0, 1.0, 10)[None, None, :, None]
    channel = np.linspace(0.5, 1.5, 6)[None, None, None, :]
    amplitude, gradient, interaction = rng.normal(size=(3, sample_count, 1, 1, 1))
    unit_fields = (
        0.75
        + 0.25 * amplitude * channel
        + 0.20 * gradient * row
        + 0.20 * interaction * row * column * channel
        + 0.05 * rng.normal(size=(sample_count, 11, 10, 6))
    )
    loads = rng.uniform(1.0, 3.0, size=sample_count)
    fields = unit_fields * loads[:, None, None, None]
    target_ratio = 2.0 + 0.5 * amplitude.ravel() + 0.2 * gradient.ravel()
    targets = loads * (target_ratio + 0.02 * rng.normal(size=sample_count))
    normalized_fields, normalized_targets = load_normalize(fields, targets, loads)
    train, test = np.split(rng.permutation(sample_count), [72])

    train_raw = raw_features(normalized_fields[train])
    test_raw = raw_features(normalized_fields[test])
    pca = TrainingPCA(components=12).fit(train_raw)
    feature_sets = {
        "Raw": (train_raw, test_raw),
        "PCA/scikit-learn": (pca.transform(train_raw), pca.transform(test_raw)),
    }

    tucker = TrainingTucker((4, 5, 3)).fit(normalized_fields[train])
    feature_sets["Tucker/TensorLy"] = (
        tucker.transform(normalized_fields[train]),
        tucker.transform(normalized_fields[test]),
    )

    # Retain fewer pair directions than the centered training rank bound.
    for name, projector in (
        ("HDMR/HDMRLib", HDMRPairProjector(pair_coordinates=24, component_backend="hdmrlib")),
        ("EMPR-DAS/HDMRLib", EMPRPairProjector(pair_coordinates=24, component_backend="hdmrlib")),
    ):
        projector.fit(normalized_fields[train])
        feature_sets[name] = (
            projector.transform(normalized_fields[train]),
            projector.transform(normalized_fields[test]),
        )

    baseline_ratios = np.full(test.size, normalized_targets[train].mean())
    baseline = inverse_load_normalize(baseline_ratios, loads[test])
    baseline_mae = np.mean(np.abs(baseline - targets[test]))
    print(f"Training-mean baseline synthetic_MAE={baseline_mae:.4f}")
    for name, (train_x, test_x) in feature_sets.items():
        model = ridge_pipeline(alpha=1.0).fit(train_x, normalized_targets[train])
        prediction = inverse_load_normalize(model.predict(test_x), loads[test])
        mae = np.mean(np.abs(prediction - targets[test]))
        print(f"{name:20s} features={train_x.shape[1]:3d} synthetic_MAE={mae:.4f}")


if __name__ == "__main__":
    main()
