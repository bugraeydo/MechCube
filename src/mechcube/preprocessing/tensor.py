"""Extraction-order tensor transformations used by the first-paper benchmark."""

from __future__ import annotations

import numpy as np


def reshape_extraction_order(values: np.ndarray, shape: tuple[int, int] = (11, 10)):
    array = np.asarray(values)
    if array.ndim != 3 or array.shape[1:] != (110, 6):
        raise ValueError("expected an array shaped (samples, 110, 6)")
    if shape[0] * shape[1] != 110:
        raise ValueError("the extraction-order shape must contain 110 locations")
    return array.reshape(array.shape[0], shape[0], shape[1], 6)


def flatten_raw(tensors: np.ndarray) -> np.ndarray:
    array = np.asarray(tensors)
    if array.ndim != 4 or array.shape[1:] != (11, 10, 6):
        raise ValueError("expected an array shaped (samples, 11, 10, 6)")
    return array.reshape(array.shape[0], 660)

