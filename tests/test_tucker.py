import numpy as np

from mechcube.representations import TrainingTucker


def test_tucker_coordinate_dimensions():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(14, 11, 10, 6))
    assert TrainingTucker((4, 10, 3)).fit_transform(x).shape == (14, 120)
    assert TrainingTucker((8, 10, 3)).fit_transform(x).shape == (14, 240)

