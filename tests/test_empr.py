import numpy as np

from mechcube.representations import (
    EMPRPairProjector,
    empr_components,
    empr_components_vectorized,
)


def test_empr_das_coordinate_count():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(24, 11, 10, 6))
    parts = empr_components(x)
    assert parts["main"].shape == (24, 28)
    features = EMPRPairProjector().fit(x).transform(x[:4])
    assert features.shape == (4, 240)
    assert np.all(np.isfinite(features))


def test_vectorized_empr_matches_hdmrlib():
    rng = np.random.default_rng(113)
    x = rng.normal(size=(3, 11, 10, 6))
    reference = empr_components(x, backend="hdmrlib")
    vectorized = empr_components_vectorized(x)
    for name in reference:
        assert np.allclose(vectorized[name], reference[name], atol=1e-12, rtol=1e-12)
