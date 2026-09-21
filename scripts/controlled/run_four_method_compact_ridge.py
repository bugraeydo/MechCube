"""Four-method compact-feature comparison at exact 120/240 coefficients."""

from __future__ import annotations

import json
import math
import time
import argparse
from pathlib import Path

import numpy as np
from physics_target_override import apply_target_override

from run_shared_tucker_core_pareto import (
    CanonicalRaw,
    MANIFEST_PATH,
    ROOT,
    batches,
    choose_ranks,
    eigensystem,
    fit_channel_statistics,
    fit_flat_covariance_and_mean,
    fit_mode_covariances,
    fit_ridge,
    metrics,
    normalized,
    paired_family_bootstrap,
    pca_features,
    read_manifest,
    tucker_features,
)


BUDGETS = (120, 240)
PAIR_NAMES = ("g12", "g13", "g23")
PAIR_SHAPES = {"g12": (11, 10), "g13": (11, 6), "g23": (10, 6)}


def hdmr_components(tensor: np.ndarray) -> dict[str, np.ndarray]:
    g0 = tensor.mean(axis=(1, 2, 3), dtype=np.float64)
    g1 = tensor.mean(axis=(2, 3), dtype=np.float64) - g0[:, None]
    g2 = tensor.mean(axis=(1, 3), dtype=np.float64) - g0[:, None]
    g3 = tensor.mean(axis=(1, 2), dtype=np.float64) - g0[:, None]
    g12 = (
        tensor.mean(axis=3, dtype=np.float64)
        - g0[:, None, None]
        - g1[:, :, None]
        - g2[:, None, :]
    )
    g13 = (
        tensor.mean(axis=2, dtype=np.float64)
        - g0[:, None, None]
        - g1[:, :, None]
        - g3[:, None, :]
    )
    g23 = (
        tensor.mean(axis=1, dtype=np.float64)
        - g0[:, None, None]
        - g2[:, :, None]
        - g3[:, None, :]
    )
    return {
        "main": np.concatenate((g0[:, None], g1, g2, g3), axis=1),
        "g12": g12.reshape(len(tensor), -1),
        "g13": g13.reshape(len(tensor), -1),
        "g23": g23.reshape(len(tensor), -1),
    }


def empr_components(tensor: np.ndarray) -> dict[str, np.ndarray]:
    n1, n2, n3 = tensor.shape[1:]
    s1 = tensor.mean(axis=(2, 3), dtype=np.float64)
    s2 = tensor.mean(axis=(1, 3), dtype=np.float64)
    s3 = tensor.mean(axis=(1, 2), dtype=np.float64)
    g0 = np.einsum(
        "nijk,ni,nj,nk->n", tensor, s1, s2, s3, optimize=True
    ) / (n1 * n2 * n3)
    g1 = (
        np.einsum("nijk,nj,nk->ni", tensor, s2, s3, optimize=True)
        / (n2 * n3)
        - g0[:, None] * s1
    )
    g2 = (
        np.einsum("nijk,ni,nk->nj", tensor, s1, s3, optimize=True)
        / (n1 * n3)
        - g0[:, None] * s2
    )
    g3 = (
        np.einsum("nijk,ni,nj->nk", tensor, s1, s2, optimize=True)
        / (n1 * n2)
        - g0[:, None] * s3
    )
    g12 = (
        np.einsum("nijk,nk->nij", tensor, s3, optimize=True) / n3
        - g0[:, None, None] * s1[:, :, None] * s2[:, None, :]
        - g1[:, :, None] * s2[:, None, :]
        - g2[:, None, :] * s1[:, :, None]
    )
    g13 = (
        np.einsum("nijk,nj->nik", tensor, s2, optimize=True) / n2
        - g0[:, None, None] * s1[:, :, None] * s3[:, None, :]
        - g1[:, :, None] * s3[:, None, :]
        - g3[:, None, :] * s1[:, :, None]
    )
    g23 = (
        np.einsum("nijk,ni->njk", tensor, s1, optimize=True) / n1
        - g0[:, None, None] * s2[:, :, None] * s3[:, None, :]
        - g2[:, :, None] * s3[:, None, :]
        - g3[:, None, :] * s2[:, :, None]
    )
    return {
        "main": np.concatenate((g0[:, None], g1, g2, g3), axis=1),
        "g12": g12.reshape(len(tensor), -1),
        "g13": g13.reshape(len(tensor), -1),
        "g23": g23.reshape(len(tensor), -1),
    }


def component_batch(
    source: CanonicalRaw,
    indices: np.ndarray,
    method: str,
) -> dict[str, np.ndarray]:
    tensor = source.get(indices)
    if method == "HDMR":
        return hdmr_components(tensor)
    if method == "EMPR":
        return empr_components(tensor)
    raise ValueError(method)


def fit_component_statistics(
    source: CanonicalRaw, train: np.ndarray, method: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    dimensions = {"main": 28, "g12": 110, "g13": 66, "g23": 60}
    sums = {
        name: np.zeros(dimension, dtype=np.float64)
        for name, dimension in dimensions.items()
    }
    sums_sq = {
        name: np.zeros(dimension, dtype=np.float64)
        for name, dimension in dimensions.items()
    }
    count = 0
    for indices in batches(train):
        parts = component_batch(source, indices, method)
        for name, values in parts.items():
            sums[name] += values.sum(axis=0)
            sums_sq[name] += np.sum(values**2, axis=0)
        count += len(indices)
    means = {name: values / count for name, values in sums.items()}
    scales = {
        name: np.sqrt(
            np.maximum(sums_sq[name] / count - means[name] ** 2, 1e-20)
        )
        for name in sums
    }
    return means, scales


def fit_pair_bases(
    source: CanonicalRaw,
    train: np.ndarray,
    method: str,
    means: dict[str, np.ndarray],
    scales: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    covariances = {
        name: np.zeros((int(np.prod(PAIR_SHAPES[name])),) * 2, dtype=np.float64)
        for name in PAIR_NAMES
    }
    for indices in batches(train):
        parts = component_batch(source, indices, method)
        for name in PAIR_NAMES:
            z = (parts[name] - means[name]) / scales[name]
            covariances[name] += z.T @ z
    values, bases = {}, {}
    for name in PAIR_NAMES:
        values[name], bases[name] = eigensystem(covariances[name])
    return values, bases


def coefficient_order(
    eigenvalues: dict[str, np.ndarray], maximum_pair_coefficients: int
) -> list[tuple[str, int, float]]:
    candidates = [
        (name, index, float(value))
        for name in PAIR_NAMES
        for index, value in enumerate(eigenvalues[name])
    ]
    candidates.sort(key=lambda item: item[2], reverse=True)
    return candidates[:maximum_pair_coefficients]


def component_features(
    source: CanonicalRaw,
    indices: np.ndarray,
    method: str,
    means: dict[str, np.ndarray],
    scales: dict[str, np.ndarray],
    bases: dict[str, np.ndarray],
    order: list[tuple[str, int, float]],
) -> np.ndarray:
    output = np.empty((len(indices), 28 + len(order)), dtype=np.float32)
    required = {
        name: max(
            (index for branch, index, _ in order if branch == name),
            default=-1,
        )
        + 1
        for name in PAIR_NAMES
    }
    cursor = 0
    for batch_indices in batches(indices):
        parts = component_batch(source, batch_indices, method)
        count = len(batch_indices)
        output[cursor : cursor + count, :28] = (
            (parts["main"] - means["main"]) / scales["main"]
        ).astype(np.float32)
        projections = {}
        for name in PAIR_NAMES:
            z = (parts[name] - means[name]) / scales[name]
            projections[name] = z @ bases[name][:, : required[name]]
        for output_index, (name, component_index, _) in enumerate(order, start=28):
            output[cursor : cursor + count, output_index] = projections[name][
                :, component_index
            ]
        cursor += count
    return output


def train_component_method(
    source: CanonicalRaw,
    subsets: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    test_load: np.ndarray,
    method: str,
) -> tuple[dict[str, dict[str, object]], dict[str, np.ndarray], dict[str, object]]:
    means, scales = fit_component_statistics(source, subsets["train"], method)
    eigenvalues, bases = fit_pair_bases(
        source, subsets["train"], method, means, scales
    )
    max_order = coefficient_order(eigenvalues, max(BUDGETS) - 28)
    max_features = {
        name: component_features(
            source, indices, method, means, scales, bases, max_order
        )
        for name, indices in subsets.items()
    }
    outcomes, predictions = {}, {}
    for budget in BUDGETS:
        feature_sets = {
            name: values[:, :budget] for name, values in max_features.items()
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
        predictions[str(budget)] = outcome.pop("_test_predicted_ratio") * test_load
        pair_order = max_order[: budget - 28]
        outcome["coefficient_count"] = budget
        outcome["main_coefficient_count"] = 28
        outcome["pair_coefficient_allocation"] = {
            name: int(sum(branch == name for branch, _, _ in pair_order))
            for name in PAIR_NAMES
        }
        outcomes[str(budget)] = outcome
    basis_report = {
        "pair_dimensions": {
            name: int(np.prod(PAIR_SHAPES[name])) for name in PAIR_NAMES
        },
        "position_standardization": "train-only mean/std for every component entry",
        "allocation_rule": (
            "retain all 28 main coefficients, then select pair principal "
            "components by descending train eigenvalue across branches"
        ),
    }
    return outcomes, predictions, basis_report


def train_tucker_and_pca(
    source: CanonicalRaw,
    subsets: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    test_load: np.ndarray,
) -> tuple[
    dict[str, dict[str, dict[str, object]]],
    dict[str, dict[str, np.ndarray]],
]:
    channel_mean, channel_scale = fit_channel_statistics(
        source, subsets["train"]
    )
    covariances = fit_mode_covariances(
        source, subsets["train"], channel_mean, channel_scale
    )
    systems = [eigensystem(covariance) for covariance in covariances]
    mode_values = [item[0] for item in systems]
    mode_bases = [item[1] for item in systems]
    flat_covariance, flat_mean = fit_flat_covariance_and_mean(
        source, subsets["train"], channel_mean, channel_scale
    )
    pca_values, pca_vectors = eigensystem(flat_covariance)

    outcomes = {"Shared Tucker": {}, "Flat PCA": {}}
    predictions = {"Shared Tucker": {}, "Flat PCA": {}}
    for budget in BUDGETS:
        ranks = choose_ranks(mode_values, budget)
        tucker_sets = {
            name: tucker_features(
                source,
                indices,
                channel_mean,
                channel_scale,
                mode_bases,
                ranks,
            )
            for name, indices in subsets.items()
        }
        tucker = fit_ridge(
            tucker_sets["train"],
            tucker_sets["validation"],
            tucker_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
        predictions["Shared Tucker"][str(budget)] = (
            tucker.pop("_test_predicted_ratio") * test_load
        )
        tucker["ranks"] = list(ranks)
        tucker["coefficient_count"] = int(np.prod(ranks))
        outcomes["Shared Tucker"][str(budget)] = tucker

        pca_sets = {
            name: pca_features(
                source,
                indices,
                channel_mean,
                channel_scale,
                flat_mean,
                pca_vectors[:, :budget],
            )
            for name, indices in subsets.items()
        }
        pca = fit_ridge(
            pca_sets["train"],
            pca_sets["validation"],
            pca_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
        predictions["Flat PCA"][str(budget)] = (
            pca.pop("_test_predicted_ratio") * test_load
        )
        pca["coefficient_count"] = budget
        pca["retained_variance_fraction"] = float(
            np.sum(pca_values[:budget]) / np.sum(pca_values)
        )
        outcomes["Flat PCA"][str(budget)] = pca
    return outcomes, predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        type=Path,
        default=ROOT / "splits" / "grouped_load_family_seed42.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "four_method_compact_ridge_seed42.json",
    )
    parser.add_argument("--target-csv", type=Path)
    parser.add_argument(
        "--target-column",
        default="inner_plateau_k1_mean_contours_1_3",
    )
    args = parser.parse_args()
    split_path = args.split.resolve()
    output_path = args.output.resolve()
    started = time.perf_counter()
    manifest = read_manifest(MANIFEST_PATH)
    split = np.load(split_path)
    subsets = {
        "train": split["train_raw_idx"].astype(np.int64),
        "validation": split["val_raw_idx"].astype(np.int64),
        "test": split["test_raw_idx"].astype(np.int64),
    }
    if args.target_csv is not None:
        apply_target_override(
            manifest,
            args.target_csv,
            args.target_column,
            np.concatenate(list(subsets.values())),
        )
    source = CanonicalRaw(manifest)
    targets = {
        name: manifest["K1_target"][indices] / manifest["load_mpa"][indices]
        for name, indices in subsets.items()
    }
    test_load = manifest["load_mpa"][subsets["test"]]
    actual_k1 = targets["test"] * test_load
    family_ids = manifest["load_family_id"][subsets["test"]]

    base_outcomes, base_predictions = train_tucker_and_pca(
        source, subsets, targets, test_load
    )
    outcomes = dict(base_outcomes)
    predictions = dict(base_predictions)
    component_reports = {}
    for method in ("HDMR", "EMPR"):
        method_outcomes, method_predictions, method_report = train_component_method(
            source, subsets, targets, test_load, method
        )
        outcomes[method] = method_outcomes
        predictions[method] = method_predictions
        component_reports[method] = method_report

    comparisons = {}
    methods = ("Shared Tucker", "Flat PCA", "HDMR", "EMPR")
    for budget in BUDGETS:
        key = str(budget)
        comparisons[key] = {}
        for first_index, first in enumerate(methods):
            for second in methods[first_index + 1 :]:
                name = f"{first}_minus_{second}"
                comparisons[key][name] = paired_family_bootstrap(
                    actual_k1,
                    predictions[first][key],
                    predictions[second][key],
                    family_ids,
                )
        print(f"\nBudget {budget}")
        for method in methods:
            print(
                f"  {method:13s} "
                f"MAE={outcomes[method][key]['test_K1_metrics']['mae']:.3f}"
            )

    geometry = manifest["geometry"][subsets["test"]]
    has_holes = manifest["has_holes"][subsets["test"]]
    strata = np.asarray(
        [
            ("Holes_" if holes else "NoHoles_") + geom
            for geom, holes in zip(geometry, has_holes)
        ],
        dtype=str,
    )
    subgroup_metrics = {}
    for budget in BUDGETS:
        key = str(budget)
        subgroup_metrics[key] = {}
        for stratum in np.unique(strata):
            mask = strata == stratum
            subgroup_metrics[key][stratum] = {
                "n_samples": int(np.sum(mask)),
                "n_families": int(len(np.unique(family_ids[mask]))),
                "methods": {
                    method: metrics(
                        actual_k1[mask], predictions[method][key][mask]
                    )
                    for method in methods
                },
            }

    payload = {
        "experiment": "four-method exact coefficient-budget Ridge comparison",
        "split": split_path.name,
        "budgets": list(BUDGETS),
        "target": (
            f"{args.target_column}/load from {args.target_csv.resolve()}"
            if args.target_csv is not None
            else "K1/load, converted to K1 for primary metrics"
        ),
        "common_predictor": "Ridge with validation-selected alpha",
        "g123_included": False,
        "component_method_definition": (
            "28 exact g0-g1-g2-g3 coefficients plus shared-PCA coefficients "
            "from g12/g13/g23"
        ),
        "outcomes": outcomes,
        "component_basis_reports": component_reports,
        "paired_family_bootstrap": comparisons,
        "subgroup_metrics": subgroup_metrics,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    prediction_payload = {
        "test_raw_idx": subsets["test"],
        "sample_id": manifest["sample_id"][subsets["test"]],
        "load_family_id": family_ids,
        "K1_actual": actual_k1.astype(np.float32),
    }
    for method in methods:
        safe_method = method.lower().replace(" ", "_")
        for budget in BUDGETS:
            prediction_payload[
                f"{safe_method}_{budget}_K1_predicted"
            ] = predictions[method][str(budget)].astype(np.float32)
    prediction_path = output_path.with_suffix(".npz")
    np.savez_compressed(prediction_path, **prediction_payload)
    print(f"\nSaved: {output_path}")
    print(f"Saved: {prediction_path}")


if __name__ == "__main__":
    main()
