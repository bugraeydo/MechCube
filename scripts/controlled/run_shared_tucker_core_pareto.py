"""Shared-basis Tucker versus flat PCA at matched coefficient budgets.

Both bases are fitted on the grouped training split only. Each sample is divided
by load, normalized with train-only channel statistics, and represented by B
coefficients. Ridge regression then predicts K1/load using exactly the same
train/validation/test samples and alpha-selection rule.
"""

from __future__ import annotations

import json
import math
import time
import csv
import argparse
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from mechcube.utils.dataset_paths import resolve_manifest, resolve_raw, resolve_split


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MECHCUBE_DATA_ROOT", ROOT / "data_external"))
MANIFEST_PATH = resolve_manifest(ROOT, DATA_ROOT)
NO_HOLES_RAW = resolve_raw(DATA_ROOT, holes=False)
HOLES_RAW = resolve_raw(DATA_ROOT, holes=True)


def benchmark_split(relative: str) -> Path:
    return resolve_split(ROOT, DATA_ROOT, relative)

BUDGETS = (32, 64, 128, 256)
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
BATCH_SIZE = 2048


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residual = predicted - actual
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(
            1.0
            - np.sum(residual**2)
            / np.sum((actual - np.mean(actual)) ** 2)
        ),
        "bias": float(np.mean(residual)),
    }


def read_manifest(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "sample_id": np.asarray([row["sample_id"] for row in rows], dtype=str),
        "raw_source_group": np.asarray(
            [row["raw_source_group"] for row in rows], dtype=str
        ),
        "raw_index": np.asarray([int(row["raw_index"]) for row in rows]),
        "load_mpa": np.asarray([float(row["load_mpa"]) for row in rows]),
        "K1_target": np.asarray([float(row["K1_target"]) for row in rows]),
        "load_family_id": np.asarray(
            [row["load_family_id"] for row in rows], dtype=str
        ),
        "geometry": np.asarray([row["geometry"] for row in rows], dtype=str),
        "has_holes": np.asarray(
            [row["has_holes"].strip().lower() == "true" for row in rows],
            dtype=bool,
        ),
    }


class CanonicalRaw:
    def __init__(self, manifest: dict[str, np.ndarray]):
        self.manifest = manifest
        self.no_holes = np.load(NO_HOLES_RAW, mmap_mode="r")
        self.holes = np.load(HOLES_RAW, mmap_mode="r")
        self.group = manifest["raw_source_group"]
        self.local_index = manifest["raw_index"].astype(np.int64)
        self.loads = manifest["load_mpa"].astype(np.float64)

    def get(self, canonical_indices: np.ndarray) -> np.ndarray:
        output = np.empty((len(canonical_indices), 110, 6), dtype=np.float64)
        groups = self.group[canonical_indices]
        local = self.local_index[canonical_indices]
        no_holes_mask = groups == "raw_data_three_case"
        holes_mask = groups == "all_holes_raw_data_three_case"
        output[no_holes_mask] = self.no_holes[local[no_holes_mask]]
        # Canonical raw indices concatenate the 60,589 no-hole samples first.
        output[holes_mask] = self.holes[
            local[holes_mask] - self.no_holes.shape[0]
        ]
        if not np.all(no_holes_mask | holes_mask):
            raise RuntimeError("Unknown raw source group in selected indices.")
        output /= self.loads[canonical_indices, None, None]
        return output.reshape(len(canonical_indices), 11, 10, 6)


def batches(indices: np.ndarray):
    for start in range(0, len(indices), BATCH_SIZE):
        yield indices[start : start + BATCH_SIZE]


def fit_channel_statistics(
    source: CanonicalRaw, train_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(6, dtype=np.float64)
    total_sq = np.zeros(6, dtype=np.float64)
    count = 0
    for batch_indices in batches(train_indices):
        x = source.get(batch_indices)
        total += x.sum(axis=(0, 1, 2))
        total_sq += np.sum(x**2, axis=(0, 1, 2))
        count += int(np.prod(x.shape[:3]))
    mean = total / count
    variance = np.maximum(total_sq / count - mean**2, 1e-20)
    return mean, np.sqrt(variance)


def normalized(
    source: CanonicalRaw,
    indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    return (source.get(indices) - mean[None, None, None, :]) / scale[
        None, None, None, :
    ]


def fit_mode_covariances(
    source: CanonicalRaw,
    train_indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> list[np.ndarray]:
    covariances = [
        np.zeros((11, 11), dtype=np.float64),
        np.zeros((10, 10), dtype=np.float64),
        np.zeros((6, 6), dtype=np.float64),
    ]
    for batch_indices in batches(train_indices):
        x = normalized(source, batch_indices, mean, scale)
        covariances[0] += np.einsum("bijk,bljk->il", x, x, optimize=True)
        covariances[1] += np.einsum("bijk,bilk->jl", x, x, optimize=True)
        covariances[2] += np.einsum("bijk,bijl->kl", x, x, optimize=True)
    return covariances


def eigensystem(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return np.maximum(values[order], 0.0), vectors[:, order]


def choose_ranks(mode_values: list[np.ndarray], budget: int) -> tuple[int, int, int]:
    cumulative = [np.cumsum(values) / np.sum(values) for values in mode_values]
    best_score = -np.inf
    best = (1, 1, 1)
    for r0 in range(1, 12):
        for r1 in range(1, 11):
            for r2 in range(1, 7):
                if r0 * r1 * r2 > budget:
                    continue
                score = math.prod(
                    (
                        cumulative[0][r0 - 1],
                        cumulative[1][r1 - 1],
                        cumulative[2][r2 - 1],
                    )
                )
                # Prefer more coefficients only when the energy proxy is tied.
                tie_break = (r0 * r1 * r2) / budget * 1e-12
                if score + tie_break > best_score:
                    best_score = score + tie_break
                    best = (r0, r1, r2)
    return best


def tucker_features(
    source: CanonicalRaw,
    indices: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    bases: list[np.ndarray],
    ranks: tuple[int, int, int],
) -> np.ndarray:
    output = np.empty((len(indices), int(np.prod(ranks))), dtype=np.float32)
    cursor = 0
    u0, u1, u2 = [basis[:, :rank] for basis, rank in zip(bases, ranks)]
    for batch_indices in batches(indices):
        x = normalized(source, batch_indices, mean, scale)
        core = np.einsum(
            "bijk,ia,jc,kd->bacd", x, u0, u1, u2, optimize=True
        )
        output[cursor : cursor + len(batch_indices)] = core.reshape(
            len(batch_indices), -1
        ).astype(np.float32)
        cursor += len(batch_indices)
    return output


def fit_flat_covariance_and_mean(
    source: CanonicalRaw,
    train_indices: np.ndarray,
    channel_mean: np.ndarray,
    channel_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    flat_mean = np.zeros(660, dtype=np.float64)
    count = 0
    for batch_indices in batches(train_indices):
        x = normalized(
            source, batch_indices, channel_mean, channel_scale
        ).reshape(len(batch_indices), -1)
        flat_mean += x.sum(axis=0)
        count += len(x)
    flat_mean /= count

    covariance = np.zeros((660, 660), dtype=np.float64)
    for batch_indices in batches(train_indices):
        x = normalized(
            source, batch_indices, channel_mean, channel_scale
        ).reshape(len(batch_indices), -1)
        x -= flat_mean
        covariance += x.T @ x
    return covariance, flat_mean


def pca_features(
    source: CanonicalRaw,
    indices: np.ndarray,
    channel_mean: np.ndarray,
    channel_scale: np.ndarray,
    flat_mean: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    output = np.empty((len(indices), basis.shape[1]), dtype=np.float32)
    cursor = 0
    for batch_indices in batches(indices):
        x = normalized(
            source, batch_indices, channel_mean, channel_scale
        ).reshape(len(batch_indices), -1)
        output[cursor : cursor + len(x)] = ((x - flat_mean) @ basis).astype(
            np.float32
        )
        cursor += len(x)
    return output


def fit_ridge(
    train_x: np.ndarray,
    val_x: np.ndarray,
    test_x: np.ndarray,
    train_y: np.ndarray,
    val_y: np.ndarray,
    test_y: np.ndarray,
    test_load: np.ndarray,
) -> dict[str, object]:
    feature_mean = train_x.mean(axis=0, dtype=np.float64)
    feature_scale = train_x.std(axis=0, dtype=np.float64)
    feature_scale = np.maximum(feature_scale, 1e-8)
    train_z = (train_x - feature_mean) / feature_scale
    val_z = (val_x - feature_mean) / feature_scale
    test_z = (test_x - feature_mean) / feature_scale

    candidates = []
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha)
        model.fit(train_z, train_y)
        prediction = model.predict(val_z)
        candidates.append(
            {"alpha": alpha, "val_mae_ratio": float(np.mean(np.abs(prediction - val_y)))}
        )
    best = min(candidates, key=lambda item: item["val_mae_ratio"])
    final_x = np.concatenate((train_z, val_z), axis=0)
    final_y = np.concatenate((train_y, val_y), axis=0)
    model = Ridge(alpha=best["alpha"])
    model.fit(final_x, final_y)
    predicted_ratio = model.predict(test_z)
    return {
        "selected_alpha": best["alpha"],
        "validation_candidates": candidates,
        "test_K1_metrics": metrics(test_y * test_load, predicted_ratio * test_load),
        "test_K1_over_load_metrics": metrics(test_y, predicted_ratio),
        "_test_predicted_ratio": predicted_ratio,
    }


def paired_family_bootstrap(
    actual: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    family_ids: np.ndarray,
    draws: int = 10000,
) -> dict[str, float]:
    unique = np.unique(family_ids)
    family_difference = np.asarray(
        [
            np.mean(np.abs(prediction_a[family_ids == family] - actual[family_ids == family]))
            - np.mean(np.abs(prediction_b[family_ids == family] - actual[family_ids == family]))
            for family in unique
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(42042)
    sampled = rng.integers(0, len(unique), size=(draws, len(unique)))
    distribution = family_difference[sampled].mean(axis=1)
    return {
        "a_minus_b_family_macro_mae": float(np.mean(family_difference)),
        "ci95_low": float(np.quantile(distribution, 0.025)),
        "ci95_high": float(np.quantile(distribution, 0.975)),
        "probability_a_better_than_b": float(np.mean(distribution < 0.0)),
        "family_count": int(len(unique)),
        "bootstrap_draws": draws,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(11, 22, 42), default=42)
    args = parser.parse_args()
    split_path = ROOT / "splits" / f"grouped_load_family_seed{args.seed}.npz"
    output_path = (
        ROOT / "results" / f"shared_tucker_core_pareto_seed{args.seed}.json"
    )
    started = time.perf_counter()
    manifest = read_manifest(MANIFEST_PATH)
    split = np.load(split_path)
    subset_indices = {
        "train": split["train_raw_idx"].astype(np.int64),
        "validation": split["val_raw_idx"].astype(np.int64),
        "test": split["test_raw_idx"].astype(np.int64),
    }
    source = CanonicalRaw(manifest)
    channel_mean, channel_scale = fit_channel_statistics(
        source, subset_indices["train"]
    )
    covariances = fit_mode_covariances(
        source, subset_indices["train"], channel_mean, channel_scale
    )
    mode_systems = [eigensystem(covariance) for covariance in covariances]
    mode_values = [system[0] for system in mode_systems]
    mode_bases = [system[1] for system in mode_systems]

    targets = {
        name: manifest["K1_target"][indices] / manifest["load_mpa"][indices]
        for name, indices in subset_indices.items()
    }
    test_load = manifest["load_mpa"][subset_indices["test"]]

    flat_covariance, flat_mean = fit_flat_covariance_and_mean(
        source,
        subset_indices["train"],
        channel_mean,
        channel_scale,
    )
    pca_values, pca_vectors = eigensystem(flat_covariance)

    results = {"shared_tucker_core": {}, "flat_pca": {}}
    prediction_cache = {"shared_tucker_core": {}, "flat_pca": {}}
    for budget in BUDGETS:
        ranks = choose_ranks(mode_values, budget)
        features = {
            name: tucker_features(
                source,
                indices,
                channel_mean,
                channel_scale,
                mode_bases,
                ranks,
            )
            for name, indices in subset_indices.items()
        }
        outcome = fit_ridge(
            features["train"],
            features["validation"],
            features["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
        outcome["ranks"] = list(ranks)
        outcome["coefficient_count"] = int(np.prod(ranks))
        outcome["mode_energy_proxy"] = float(
            math.prod(
                np.sum(values[:rank]) / np.sum(values)
                for values, rank in zip(mode_values, ranks)
            )
        )
        prediction_cache["shared_tucker_core"][str(budget)] = outcome.pop(
            "_test_predicted_ratio"
        )
        results["shared_tucker_core"][str(budget)] = outcome

        pca_basis = pca_vectors[:, :budget]
        pca_feature_sets = {
            name: pca_features(
                source,
                indices,
                channel_mean,
                channel_scale,
                flat_mean,
                pca_basis,
            )
            for name, indices in subset_indices.items()
        }
        pca_outcome = fit_ridge(
            pca_feature_sets["train"],
            pca_feature_sets["validation"],
            pca_feature_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
        pca_outcome["coefficient_count"] = budget
        pca_outcome["retained_variance_fraction"] = float(
            np.sum(pca_values[:budget]) / np.sum(pca_values)
        )
        prediction_cache["flat_pca"][str(budget)] = pca_outcome.pop(
            "_test_predicted_ratio"
        )
        results["flat_pca"][str(budget)] = pca_outcome
        print(
            f"B={budget}: Tucker ranks={ranks}, "
            f"MAE={outcome['test_K1_metrics']['mae']:.3f}; "
            f"PCA MAE={pca_outcome['test_K1_metrics']['mae']:.3f}"
        )

    actual_k1 = targets["test"] * test_load
    test_families = manifest["load_family_id"][subset_indices["test"]]
    paired_bootstrap = {
        str(budget): paired_family_bootstrap(
            actual_k1,
            prediction_cache["shared_tucker_core"][str(budget)] * test_load,
            prediction_cache["flat_pca"][str(budget)] * test_load,
            test_families,
        )
        for budget in BUDGETS
    }

    payload = {
        "experiment": "shared-basis Tucker core versus flat PCA",
        "split": split_path.name,
        "seed": args.seed,
        "scope": {
            "train_count": int(len(subset_indices["train"])),
            "validation_count": int(len(subset_indices["validation"])),
            "test_count": int(len(subset_indices["test"])),
            "target": "K1/load; converted back to K1 for primary metrics",
            "preprocessing": (
                "raw/load then per-channel train-only z-score; all bases fitted "
                "on grouped training samples only"
            ),
            "predictor": "Ridge with alpha selected on grouped validation split",
            "coefficient_budgets": list(BUDGETS),
            "shared_basis_storage": (
                "global dictionary cost reported separately from per-sample "
                "coefficient count"
            ),
        },
        "channel_mean": channel_mean.tolist(),
        "channel_scale": channel_scale.tolist(),
        "shared_tucker_mode_energy": [
            (values / np.sum(values)).tolist() for values in mode_values
        ],
        "flat_pca_energy": (pca_values / np.sum(pca_values)).tolist(),
        "results": results,
        "paired_family_bootstrap_shared_tucker_minus_pca": paired_bootstrap,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
