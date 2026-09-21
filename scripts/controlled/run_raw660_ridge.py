"""Uncompressed Raw-660 Ridge reference for any validated split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from run_shared_tucker_core_pareto import (
    BATCH_SIZE,
    CanonicalRaw,
    MANIFEST_PATH,
    ROOT,
    batches,
    fit_channel_statistics,
    fit_ridge,
    metrics,
    normalized,
    read_manifest,
)
from physics_target_override import apply_target_override


def raw_features(
    source: CanonicalRaw,
    indices: np.ndarray,
    channel_mean: np.ndarray,
    channel_scale: np.ndarray,
) -> np.ndarray:
    output = np.empty((len(indices), 660), dtype=np.float32)
    cursor = 0
    for batch_indices in batches(indices):
        x = normalized(
            source, batch_indices, channel_mean, channel_scale
        ).reshape(len(batch_indices), -1)
        output[cursor : cursor + len(x)] = x.astype(np.float32)
        cursor += len(x)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-csv", type=Path)
    parser.add_argument(
        "--target-column",
        default="inner_plateau_k1_mean_contours_1_3",
    )
    args = parser.parse_args()
    started = time.perf_counter()

    manifest = read_manifest(MANIFEST_PATH)
    split = np.load(args.split.resolve())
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
    channel_mean, channel_scale = fit_channel_statistics(
        source, subsets["train"]
    )
    features = {
        name: raw_features(
            source, indices, channel_mean, channel_scale
        )
        for name, indices in subsets.items()
    }
    targets = {
        name: manifest["K1_target"][indices] / manifest["load_mpa"][indices]
        for name, indices in subsets.items()
    }
    test_load = manifest["load_mpa"][subsets["test"]]
    outcome = fit_ridge(
        features["train"],
        features["validation"],
        features["test"],
        targets["train"],
        targets["validation"],
        targets["test"],
        test_load,
    )
    predicted_ratio = outcome.pop("_test_predicted_ratio")
    predicted_k1 = predicted_ratio * test_load
    actual_k1 = targets["test"] * test_load

    geometry = manifest["geometry"][subsets["test"]]
    has_holes = manifest["has_holes"][subsets["test"]]
    family_ids = manifest["load_family_id"][subsets["test"]]
    strata = np.asarray(
        [
            ("Holes_" if holes else "NoHoles_") + geom
            for geom, holes in zip(geometry, has_holes)
        ]
    )
    subgroup = {
        stratum: {
            "n_samples": int(np.sum(strata == stratum)),
            "n_families": int(
                len(np.unique(family_ids[strata == stratum]))
            ),
            "K1_metrics": metrics(
                actual_k1[strata == stratum],
                predicted_k1[strata == stratum],
            ),
        }
        for stratum in np.unique(strata)
    }
    payload = {
        "experiment": "Raw-660 Ridge reference",
        "split": args.split.resolve().name,
        "input_coefficients_per_sample": 660,
        "predictor": "Ridge",
        "predictor_parameter_count": 661,
        "preprocessing": (
            "raw/load; train-only per-channel normalization; train-only "
            "per-position feature standardization inside Ridge pipeline"
        ),
        "target": (
            f"{args.target_column}/load from {args.target_csv.resolve()}"
            if args.target_csv is not None
            else "K1/load, converted to K1 for primary metrics"
        ),
        "outcome": outcome,
        "subgroup_metrics": subgroup,
        "runtime_seconds": float(time.perf_counter() - started),
        "batch_size_for_feature_build": BATCH_SIZE,
    }
    args.output.resolve().write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    prediction_path = args.output.resolve().with_suffix(".npz")
    np.savez_compressed(
        prediction_path,
        test_raw_idx=subsets["test"],
        sample_id=manifest["sample_id"][subsets["test"]],
        load_family_id=family_ids,
        K1_actual=actual_k1.astype(np.float32),
        K1_predicted=predicted_k1.astype(np.float32),
        K1_over_load_actual=targets["test"].astype(np.float32),
        K1_over_load_predicted=predicted_ratio.astype(np.float32),
        load=test_load.astype(np.float32),
    )
    print(
        f"Raw-660 {args.split.resolve().name}: "
        f"MAE={outcome['test_K1_metrics']['mae']:.3f}, "
        f"RMSE={outcome['test_K1_metrics']['rmse']:.3f}"
    )
    print(f"Saved: {args.output.resolve()}")
    print(f"Saved: {prediction_path}")


if __name__ == "__main__":
    main()
