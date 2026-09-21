import numpy as np
import pytest

from mechcube.preprocessing import (
    TrainOnlyStandardizer,
    flatten_raw,
    inverse_load_normalize,
    load_normalize,
    reshape_extraction_order,
)
from mechcube.preprocessing.splits import assert_disjoint_families


def test_load_normalization_and_inverse():
    fields = np.arange(24, dtype=float).reshape(2, 2, 2, 3) + 1
    targets = np.array([20.0, 45.0])
    loads = np.array([2.0, 5.0])
    normalized, ratio = load_normalize(fields, targets, loads)
    assert np.allclose(normalized[0], fields[0] / 2.0)
    assert np.allclose(normalized[1], fields[1] / 5.0)
    assert np.allclose(inverse_load_normalize(ratio, loads), targets)


def test_tensor_reshape_round_trip():
    raw = np.arange(3 * 110 * 6).reshape(3, 110, 6)
    tensor = reshape_extraction_order(raw)
    assert tensor.shape == (3, 11, 10, 6)
    assert np.array_equal(flatten_raw(tensor).reshape(3, 110, 6), raw)


def test_train_only_scaler_does_not_refit_on_test():
    train = np.array([[0.0, 2.0], [2.0, 4.0]])
    test = np.array([[100.0, 200.0]])
    scaler = TrainOnlyStandardizer().fit(train)
    before = scaler.mean_.copy()
    transformed = scaler.transform(test)
    assert scaler.fitted_sample_count_ == 2
    assert np.array_equal(scaler.mean_, before)
    assert transformed[0, 0] > 90


def test_split_family_leakage_check():
    assert_disjoint_families({"train": np.array(["a", "b"]), "test": np.array(["c"])})
    with pytest.raises(ValueError):
        assert_disjoint_families({"train": np.array(["a"]), "test": np.array(["a"])})

