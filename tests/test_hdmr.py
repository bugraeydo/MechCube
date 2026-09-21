import numpy as np

from mechcube.representations import HDMRPairProjector, hdmr_components


def test_hdmr_component_and_feature_dimensions():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(24, 11, 10, 6))
    parts = hdmr_components(x)
    assert parts["main"].shape == (24, 28)
    assert parts["g12"].shape[1] == 110
    assert parts["g13"].shape[1] == 66
    assert parts["g23"].shape[1] == 60
    assert HDMRPairProjector().fit(x).transform(x[:3]).shape == (3, 240)

