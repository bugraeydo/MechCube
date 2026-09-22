import numpy as np

from mechcube.representations import TrainingTucker


def test_tucker_coordinate_dimensions():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(14, 11, 10, 6))
    assert TrainingTucker((4, 10, 3)).fit_transform(x).shape == (14, 120)
    assert TrainingTucker((8, 10, 3)).fit_transform(x).shape == (14, 240)


def test_tensorly_projection_matches_explicit_contraction():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(7, 11, 10, 6))
    model = TrainingTucker((4, 5, 3)).fit(x)
    u0, u1, u2 = model.bases_
    expected = np.einsum("bijk,ia,jc,kd->bacd", x, u0, u1, u2, optimize=True)
    assert np.allclose(model.transform(x), expected.reshape(7, -1), atol=1e-12, rtol=1e-12)
