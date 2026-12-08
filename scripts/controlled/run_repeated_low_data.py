"""Repeated nested-family low-data audit for the four primary representations."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from run_four_method_compact_ridge import (
    coefficient_order,
    component_features,
    fit_component_statistics,
    fit_pair_bases,
)
from run_raw660_ridge import raw_features
from run_shared_tucker_core_pareto import (
    CanonicalRaw,
    MANIFEST_PATH,
    benchmark_split,
    ROOT,
    choose_ranks,
    eigensystem,
    fit_channel_statistics,
    fit_mode_covariances,
    fit_ridge,
    read_manifest,
    tucker_features,
)


SPLIT_PATH = benchmark_split("grouped_load_family_seed42.npz")
OUTPUT_PATH = ROOT / "results" / "repeated_low_data_five_subset_seeds.json"
PREDICTION_PATH = OUTPUT_PATH.with_suffix(".npz")
SUBSET_SEEDS = (42042, 11111, 22222, 33333, 44444)
FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)
METHODS = ("Raw-660", "Tucker-120", "Tucker-240", "HDMR-240")
BOOTSTRAP_REPLICATES = 20_000


def metric_summary(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    absolute = np.abs(error)
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(
            1.0 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)
        ),
        "bias": float(error.mean()),
        "p95_absolute_error": float(np.quantile(absolute, 0.95)),
        "p99_absolute_error": float(np.quantile(absolute, 0.99)),
    }


def hierarchical_interval(
    differences: np.ndarray,
    family_inverse: np.ndarray,
    family_count: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Resample training-subset seeds and held-out test families."""
    seed_count = differences.shape[0]
    family_means = np.empty((seed_count, family_count), dtype=np.float64)
    for seed_index in range(seed_count):
        for family_index in range(family_count):
            family_means[seed_index, family_index] = differences[
                seed_index, family_inverse == family_index
            ].mean()
    draws = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for replicate in range(BOOTSTRAP_REPLICATES):
        selected_seeds = rng.integers(0, seed_count, seed_count)
        selected_families = rng.integers(0, family_count, family_count)
        draws[replicate] = family_means[
            selected_seeds[:, None], selected_families[None, :]
        ].mean()
    return {
        "difference_definition": "method family-MAE minus Raw family-MAE",
        "observed_family_macro_difference": float(family_means.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).astype(float).tolist(),
        "probability_difference_le_zero": float(np.mean(draws <= 0.0)),
        "resampling_units": ["training_family_subset_seed", "test_load_family"],
        "replicates": BOOTSTRAP_REPLICATES,
    }


def main() -> None:
    started = time.perf_counter()
    manifest = read_manifest(MANIFEST_PATH)
    split = np.load(SPLIT_PATH)
    full_train = split["train_raw_idx"].astype(np.int64)
    validation = split["val_raw_idx"].astype(np.int64)
    test = split["test_raw_idx"].astype(np.int64)
    source = CanonicalRaw(manifest)
    train_families = np.unique(manifest["load_family_id"][full_train])
    target_validation = (
        manifest["K1_target"][validation] / manifest["load_mpa"][validation]
    )
    target_test = manifest["K1_target"][test] / manifest["load_mpa"][test]
    test_load = manifest["load_mpa"][test]
    actual_test = target_test * test_load
    test_family, family_inverse = np.unique(
        manifest["load_family_id"][test], return_inverse=True
    )

    predictions: dict[str, np.ndarray] = {}
    runs: dict[str, dict[str, object]] = {}
    for subset_seed in SUBSET_SEEDS:
        family_order = np.random.default_rng(subset_seed).permutation(
            train_families
        )
        seed_results: dict[str, object] = {}
        for fraction in FRACTIONS:
            family_count = max(1, int(round(len(train_families) * fraction)))
            retained = family_order[:family_count]
            train = full_train[
                np.isin(manifest["load_family_id"][full_train], retained)
            ]
            target_train = (
                manifest["K1_target"][train] / manifest["load_mpa"][train]
            )
            subsets = {
                "train": train,
                "validation": validation,
                "test": test,
            }

            channel_mean, channel_scale = fit_channel_statistics(source, train)
            raw_sets = {
                name: raw_features(source, indices, channel_mean, channel_scale)
                for name, indices in subsets.items()
            }
            raw_outcome = fit_ridge(
                raw_sets["train"],
                raw_sets["validation"],
                raw_sets["test"],
                target_train,
                target_validation,
                target_test,
                test_load,
            )
            raw_prediction = (
                raw_outcome.pop("_test_predicted_ratio") * test_load
            )

            covariances = fit_mode_covariances(
                source, train, channel_mean, channel_scale
            )
            systems = [eigensystem(covariance) for covariance in covariances]
            values = [system[0] for system in systems]
            bases = [system[1] for system in systems]
            method_predictions = {"Raw-660": raw_prediction}
            outcomes: dict[str, object] = {"Raw-660": raw_outcome}
            for label, budget in (("Tucker-120", 128), ("Tucker-240", 240)):
                ranks = choose_ranks(values, budget)
                feature_sets = {
                    name: tucker_features(
                        source,
                        indices,
                        channel_mean,
                        channel_scale,
                        bases,
                        ranks,
                    )
                    for name, indices in subsets.items()
                }
                outcome = fit_ridge(
                    feature_sets["train"],
                    feature_sets["validation"],
                    feature_sets["test"],
                    target_train,
                    target_validation,
                    target_test,
                    test_load,
                )
                prediction = outcome.pop("_test_predicted_ratio") * test_load
                outcome["ranks"] = list(ranks)
                outcome["coefficient_count"] = int(np.prod(ranks))
                method_predictions[label] = prediction
                outcomes[label] = outcome

            means, scales = fit_component_statistics(source, train, "HDMR")
            pair_values, pair_bases = fit_pair_bases(
                source, train, "HDMR", means, scales
            )
            order = coefficient_order(pair_values, 240 - 28)
            hdmr_sets = {
                name: component_features(
                    source,
                    indices,
                    "HDMR",
                    means,
                    scales,
                    pair_bases,
                    order,
                )
                for name, indices in subsets.items()
            }
            hdmr_outcome = fit_ridge(
                hdmr_sets["train"],
                hdmr_sets["validation"],
                hdmr_sets["test"],
                target_train,
                target_validation,
                target_test,
                test_load,
            )
            hdmr_prediction = (
                hdmr_outcome.pop("_test_predicted_ratio") * test_load
            )
            hdmr_outcome["coefficient_count"] = 240
            method_predictions["HDMR-240"] = hdmr_prediction
            outcomes["HDMR-240"] = hdmr_outcome

            fraction_key = f"{fraction:.2f}"
            for method, prediction in method_predictions.items():
                predictions[
                    f"seed{subset_seed}_{fraction_key}_{method}_K1_predicted"
                ] = prediction.astype(np.float32)
            seed_results[fraction_key] = {
                "fraction": fraction,
                "train_family_count": family_count,
                "train_sample_count": int(len(train)),
                "methods": outcomes,
            }
            print(
                f"seed={subset_seed} fraction={fraction:.0%} "
                + " ".join(
                    f"{method}={metric_summary(actual_test, prediction)['mae']:.3f}"
                    for method, prediction in method_predictions.items()
                ),
                flush=True,
            )
        runs[str(subset_seed)] = seed_results

    aggregate: dict[str, object] = {}
    bootstrap_rng = np.random.default_rng(20260730)
    for fraction in FRACTIONS:
        fraction_key = f"{fraction:.2f}"
        aggregate[fraction_key] = {}
        prediction_stack = {}
        for method in METHODS:
            stack = np.stack(
                [
                    predictions[
                        f"seed{seed}_{fraction_key}_{method}_K1_predicted"
                    ].astype(np.float64)
                    for seed in SUBSET_SEEDS
                ]
            )
            prediction_stack[method] = stack
            per_seed = [
                metric_summary(actual_test, predicted) for predicted in stack
            ]
            aggregate[fraction_key][method] = {
                "per_subset_seed": {
                    str(seed): value
                    for seed, value in zip(SUBSET_SEEDS, per_seed)
                },
                "mae_mean": float(np.mean([item["mae"] for item in per_seed])),
                "mae_sample_sd": float(
                    np.std([item["mae"] for item in per_seed], ddof=1)
                ),
                "rmse_mean": float(np.mean([item["rmse"] for item in per_seed])),
                "r2_mean": float(np.mean([item["r2"] for item in per_seed])),
            }
        raw_absolute = np.abs(prediction_stack["Raw-660"] - actual_test[None])
        for method in METHODS[1:]:
            method_absolute = np.abs(
                prediction_stack[method] - actual_test[None]
            )
            aggregate[fraction_key][method][
                "paired_hierarchical_method_minus_raw"
            ] = hierarchical_interval(
                method_absolute - raw_absolute,
                family_inverse,
                len(test_family),
                bootstrap_rng,
            )

    report = {
        "experiment": "five-seed repeated nested-family low-data audit",
        "split": SPLIT_PATH.name,
        "subset_seeds": list(SUBSET_SEEDS),
        "fractions": list(FRACTIONS),
        "methods": list(METHODS),
        "protocol": {
            "nested_within_each_subset_seed": True,
            "validation_and_test_fixed": True,
            "all_scalers_bases_allocations_refitted_per_subset": True,
            "target": "K1/load_mpa",
            "predictor": "validation-selected Ridge",
        },
        "runs": runs,
        "aggregate": aggregate,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        PREDICTION_PATH,
        test_raw_idx=test,
        sample_id=manifest["sample_id"][test],
        load_family_id=manifest["load_family_id"][test],
        K1_actual=actual_test.astype(np.float32),
        **predictions,
    )
    print(OUTPUT_PATH)
    print(PREDICTION_PATH)


if __name__ == "__main__":
    main()
