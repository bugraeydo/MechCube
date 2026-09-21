"""Leakage checks for load-family grouped partitions."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def assert_disjoint_families(assignments: Mapping[str, np.ndarray]) -> None:
    names = tuple(assignments)
    sets = {name: set(np.asarray(assignments[name], dtype=str)) for name in names}
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = sets[left] & sets[right]
            if overlap:
                raise ValueError(f"family leakage between {left} and {right}: {len(overlap)}")

