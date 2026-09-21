import numpy as np

from mechcube.metrics import family_macro_mae, regression_metrics


def test_family_macro_differs_from_sample_weighted_when_family_sizes_differ():
    actual = np.zeros(4)
    predicted = np.array([1.0, 1.0, 1.0, 9.0])
    families = np.array(["large", "large", "large", "small"])
    assert np.isclose(regression_metrics(actual, predicted)["mae"], 3.0)
    assert np.isclose(family_macro_mae(actual, predicted, families), 5.0)

