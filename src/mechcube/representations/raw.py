from __future__ import annotations

import numpy as np

from mechcube.preprocessing.tensor import flatten_raw


def raw_features(load_normalized_tensors: np.ndarray) -> np.ndarray:
    """Return the 660 extraction-order field entries per sample."""
    return flatten_raw(load_normalized_tensors)

