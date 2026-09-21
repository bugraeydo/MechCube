"""Utilities for replacing manifest K1 targets from a validated CSV."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def apply_target_override(
    manifest: dict[str, np.ndarray],
    target_csv: Path,
    target_column: str,
    required_indices: np.ndarray,
) -> None:
    values: dict[str, float] = {}
    with target_csv.resolve().open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            values[row["sample_id"]] = float(row[target_column])

    sample_ids = manifest["sample_id"].astype(str)
    missing = [
        sample_ids[index]
        for index in required_indices
        if sample_ids[index] not in values
    ]
    if missing:
        raise RuntimeError(
            f"{len(missing)} split samples missing from target override; "
            f"first={missing[0]}"
        )
    target = manifest["K1_target"].astype(np.float64, copy=True)
    for index in required_indices:
        target[index] = values[sample_ids[index]]
    manifest["K1_target"] = target
