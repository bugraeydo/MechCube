import numpy as np

from mechcube.representations import EMPRPairProjector, empr_components


def test_empr_das_coordinate_count():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(24, 11, 10, 6))
    parts = empr_components(x)
    assert parts["main"].shape == (24, 28)
    features = EMPRPairProjector().fit(x).transform(x[:4])
    assert features.shape == (4, 240)
    assert np.all(np.isfinite(features))

