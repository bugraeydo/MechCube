"""Full-data ordering/reshape sensitivity audit for shared Tucker + Ridge.

This audit does not claim physical coordinate validation. It measures whether
the current result is sensitive to arbitrary factorization of the 110-node
sequence and to a fixed random negative-control permutation.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from run_shared_tucker_core_pareto import (
    BATCH_SIZE,
    CanonicalRaw,
    MANIFEST_PATH,
    benchmark_split,
    ROOT,
    eigensystem,
    fit_ridge,
    paired_family_bootstrap,
    read_manifest,
)


SPLIT_PATH = benchmark_split("grouped_load_family_seed42.npz")
OUTPUT_PATH = ROOT / "results" / "tensorization_shape_ablation.json"
PREDICTION_PATH = OUTPUT_PATH.with_suffix(".npz")
CONFIGURATIONS = {
    "current_11x10": ((11, 10), None),
    "reshape_10x11": ((10, 11), None),
    "reshape_5x22": ((5, 22), None),
    "reshape_2x55": ((2, 55), None),
    "fixed_random_permutation_11x10": (
        (11, 10),
        np.random.default_rng(20260730).permutation(110),
    ),
}


class TensorizedSource:
    def __init__(
        self,
        base: CanonicalRaw,
        shape: tuple[int, int],
        permutation: np.ndarray | None,
    ):
        self.base = base
        self.shape = shape
        self.permutation = permutation

    def get(self, indices: np.ndarray) -> np.ndarray:
        flat = self.base.get(indices).reshape(len(indices), 110, 6)
        if self.permutation is not None:
            flat = flat[:, self.permutation, :]
        return flat.reshape(len(indices), *self.shape, 6)


def batches(indices: np.ndarray):
    for start in range(0, len(indices), BATCH_SIZE):
        yield indices[start : start + BATCH_SIZE]


def fit_channel_statistics(
    source: TensorizedSource, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(6, dtype=np.float64)
    total_sq = np.zeros(6, dtype=np.float64)
    count = 0
    for batch in batches(indices):
        values = source.get(batch)
        total += values.sum(axis=(0, 1, 2))
        total_sq += np.sum(values**2, axis=(0, 1, 2))
        count += int(np.prod(values.shape[:3]))
    mean = total / count
    variance = np.maximum(total_sq / count - mean**2, 1e-20)
    return mean, np.sqrt(variance)


def normalized(
    source: TensorizedSource,
    indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    return (source.get(indices) - mean[None, None, None, :]) / scale[
        None, None, None, :
    ]


def fit_mode_covariances(
    source: TensorizedSource,
    indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> list[np.ndarray]:
    n0, n1 = source.shape
    covariances = [
        np.zeros((n0, n0), dtype=np.float64),
        np.zeros((n1, n1), dtype=np.float64),
        np.zeros((6, 6), dtype=np.float64),
    ]
    for batch in batches(indices):
        x = normalized(source, batch, mean, scale)
        covariances[0] += np.einsum("bijk,bljk->il", x, x, optimize=True)
        covariances[1] += np.einsum("bijk,bilk->jl", x, x, optimize=True)
        covariances[2] += np.einsum("bijk,bijl->kl", x, x, optimize=True)
    return covariances


def choose_ranks(values: list[np.ndarray], budget: int) -> tuple[int, int, int]:
    cumulative = [np.cumsum(item) / np.sum(item) for item in values]
    best_score = -np.inf
    best = (1, 1, 1)
    for r0 in range(1, len(values[0]) + 1):
        for r1 in range(1, len(values[1]) + 1):
            for r2 in range(1, 7):
                count = r0 * r1 * r2
                if count > budget:
                    continue
                score = math.prod(
                    (
                        cumulative[0][r0 - 1],
                        cumulative[1][r1 - 1],
                        cumulative[2][r2 - 1],
                    )
                )
                score += count / budget * 1e-12
                if score > best_score:
                    best_score = score
                    best = (r0, r1, r2)
    return best


def features(
    source: TensorizedSource,
    indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    bases: list[np.ndarray],
    ranks: tuple[int, int, int],
) -> np.ndarray:
    output = np.empty((len(indices), int(np.prod(ranks))), dtype=np.float32)
    u0, u1, u2 = [
        basis[:, :rank] for basis, rank in zip(bases, ranks)
    ]
    cursor = 0
    for batch in batches(indices):
        x = normalized(source, batch, mean, scale)
        core = np.einsum(
            "bijk,ia,jc,kd->bacd", x, u0, u1, u2, optimize=True
        )
        output[cursor : cursor + len(batch)] = core.reshape(len(batch), -1)
        cursor += len(batch)
    return output


def main() -> None:
    started = time.perf_counter()
    manifest = read_manifest(MANIFEST_PATH)
    split = np.load(SPLIT_PATH)
    subsets = {
        "train": split["train_raw_idx"].astype(np.int64),
        "validation": split["val_raw_idx"].astype(np.int64),
        "test": split["test_raw_idx"].astype(np.int64),
    }
    targets = {
        name: manifest["K1_target"][indices] / manifest["load_mpa"][indices]
        for name, indices in subsets.items()
    }
    test_load = manifest["load_mpa"][subsets["test"]]
    actual = targets["test"] * test_load
    families = manifest["load_family_id"][subsets["test"]]
    base = CanonicalRaw(manifest)
    outcomes = {}
    predictions = {}

    for label, (shape, permutation) in CONFIGURATIONS.items():
        source = TensorizedSource(base, shape, permutation)
        mean, scale = fit_channel_statistics(source, subsets["train"])
        covariances = fit_mode_covariances(
            source, subsets["train"], mean, scale
        )
        systems = [eigensystem(covariance) for covariance in covariances]
        values = [system[0] for system in systems]
        bases = [system[1] for system in systems]
        outcomes[label] = {}
        for nominal, budget in (("120", 128), ("240", 240)):
            ranks = choose_ranks(values, budget)
            feature_sets = {
                name: features(source, indices, mean, scale, bases, ranks)
                for name, indices in subsets.items()
            }
            outcome = fit_ridge(
                feature_sets["train"],
                feature_sets["validation"],
                feature_sets["test"],
                targets["train"],
                targets["validation"],
                targets["test"],
                test_load,
            )
            prediction = outcome.pop("_test_predicted_ratio") * test_load
            outcome["ranks"] = list(ranks)
            outcome["coefficient_count"] = int(np.prod(ranks))
            outcomes[label][nominal] = outcome
            predictions[f"{label}_{nominal}_K1_predicted"] = prediction.astype(
                np.float32
            )
            print(
                f"{label} budget={nominal} ranks={ranks} "
                f"MAE={outcome['test_K1_metrics']['mae']:.3f}",
                flush=True,
            )

    reference = predictions["current_11x10_240_K1_predicted"].astype(np.float64)
    comparisons = {}
    for label in CONFIGURATIONS:
        if label == "current_11x10":
            continue
        candidate = predictions[f"{label}_240_K1_predicted"].astype(np.float64)
        comparisons[f"{label}_minus_current_11x10"] = paired_family_bootstrap(
            actual, candidate, reference, families
        )

    report = {
        "experiment": "ordering and arbitrary reshape sensitivity audit",
        "split": SPLIT_PATH.name,
        "configurations": {
            label: {
                "shape": list(shape),
                "permutation": (
                    None if permutation is None else permutation.astype(int).tolist()
                ),
            }
            for label, (shape, permutation) in CONFIGURATIONS.items()
        },
        "outcomes": outcomes,
        "paired_family_bootstrap_at_240": comparisons,
        "limitation": (
            "Coordinate-sorted and crack-aligned polar predictive tests require "
            "node coordinates. Only eight families currently have recovered "
            "coordinates; no Abaqus odbAccess runtime is installed."
        ),
        "runtime_seconds": float(time.perf_counter() - started),
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        PREDICTION_PATH,
        sample_id=manifest["sample_id"][subsets["test"]],
        load_family_id=families,
        K1_actual=actual.astype(np.float32),
        **predictions,
    )
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
