from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


SUBSETS = ("train", "val", "test")


def load_manifest_targets(path: Path) -> dict[str, np.ndarray]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows.extend(csv.DictReader(handle))
    return {
        "sample_id": np.array([row["sample_id"] for row in rows], dtype=str),
        "load": np.array([float(row["load_mpa"]) for row in rows], dtype=np.float32),
        "k1": np.array([float(row["K1_target"]) for row in rows], dtype=np.float32),
    }


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual64 = actual.astype(np.float64, copy=False)
    predicted64 = predicted.astype(np.float64, copy=False)
    error = predicted64 - actual64
    absolute = np.abs(error)
    underprediction = np.maximum(actual64 - predicted64, 0.0)
    denominator = np.maximum(np.abs(actual64), 1.0)
    value_range = float(actual64.max() - actual64.min())
    return {
        "MSE": float(np.mean(error**2)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(absolute)),
        "R2": float(r2_score(actual64, predicted64)),
        "NMAE_range": float(np.mean(absolute) / value_range),
        "bounded_relative_MAE_pct": float(100.0 * np.mean(absolute / denominator)),
        "P50_abs_error": float(np.percentile(absolute, 50)),
        "P90_abs_error": float(np.percentile(absolute, 90)),
        "P95_abs_error": float(np.percentile(absolute, 95)),
        "P99_abs_error": float(np.percentile(absolute, 99)),
        "max_abs_error": float(absolute.max()),
        "P95_underprediction": float(np.percentile(underprediction, 95)),
        "bias": float(np.mean(error)),
    }


def select_alpha(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alphas: list[float],
) -> tuple[Ridge, float, list[dict[str, float]], float]:
    trials: list[dict[str, float]] = []
    start = time.perf_counter()
    for alpha in alphas:
        model = Ridge(alpha=alpha, solver="cholesky")
        model.fit(x_train, y_train)
        prediction = model.predict(x_val)
        trials.append(
            {
                "alpha": alpha,
                "validation_MAE": float(np.mean(np.abs(prediction - y_val))),
                "validation_RMSE": float(
                    np.sqrt(np.mean((prediction - y_val) ** 2))
                ),
            }
        )
    best = min(trials, key=lambda item: (item["validation_MAE"], item["alpha"]))
    model = Ridge(alpha=best["alpha"], solver="cholesky")
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - start
    return model, float(best["alpha"]), trials, fit_seconds


def extract_features(
    raw: np.ndarray,
    indices: np.ndarray,
    feature_set: str,
    load: np.ndarray,
    normalized: bool,
) -> np.ndarray:
    if feature_set == "all":
        selected = np.asarray(raw[indices, :, :], dtype=np.float32)
    elif feature_set == "stress":
        selected = np.asarray(raw[indices, :, 3:6], dtype=np.float32)
    elif feature_set == "S22":
        selected = np.asarray(raw[indices, :, 4:5], dtype=np.float32)
    else:
        raise ValueError(feature_set)
    if normalized:
        selected /= load[indices, None, None]
    return selected


def fit_channel_scaler(train: np.ndarray) -> dict[str, np.ndarray]:
    mean = np.mean(train, axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.std(train, axis=(0, 1), dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    return {"mean": mean, "std": std}


def apply_channel_scaler(
    array: np.ndarray,
    scaler: dict[str, np.ndarray],
) -> np.ndarray:
    scaled = (array - scaler["mean"][None, None, :]) / scaler["std"][None, None, :]
    return scaled.reshape(len(array), -1).astype(np.float32, copy=False)


def evaluate_feature_matrix(
    *,
    split_name: str,
    feature_set: str,
    target_name: str,
    representation_name: str,
    x: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    load: dict[str, np.ndarray],
    sample_id: dict[str, np.ndarray],
    alphas: list[float],
    output_dir: Path,
    preprocessing_seconds: float,
    pca_components: int | None = None,
    scaler: dict[str, np.ndarray],
    pca: PCA | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model, alpha, trials, fit_seconds = select_alpha(
        x["train"], target["train"], x["val"], target["val"], alphas
    )
    rows: list[dict[str, Any]] = []
    test_payload: dict[str, np.ndarray] = {}
    for subset in ("val", "test"):
        start = time.perf_counter()
        fitted_prediction = model.predict(x[subset])
        inference_seconds = time.perf_counter() - start
        if target_name == "K1_over_load":
            k1_prediction = fitted_prediction * load[subset]
        else:
            k1_prediction = fitted_prediction
        k1_actual = (
            target[subset] * load[subset]
            if target_name == "K1_over_load"
            else target[subset]
        )
        row = {
            "split": split_name,
            "model": representation_name,
            "feature_set": feature_set,
            "fit_target": target_name,
            "pca_components": pca_components or 0,
            "evaluation_subset": subset,
            "best_alpha": alpha,
            "train_rows": len(x["train"]),
            "evaluation_rows": len(x[subset]),
            "preprocessing_seconds": preprocessing_seconds,
            "ridge_fit_seconds": fit_seconds,
            "inference_seconds": inference_seconds,
            **{f"K1_{key}": value for key, value in metrics(k1_actual, k1_prediction).items()},
            **{
                f"fit_target_{key}": value
                for key, value in metrics(target[subset], fitted_prediction).items()
            },
        }
        rows.append(row)
        if subset == "test":
            test_payload = {
                "sample_id": sample_id[subset],
                "K1_actual": k1_actual,
                "K1_predicted": k1_prediction,
                "fit_target_actual": target[subset],
                "fit_target_predicted": fitted_prediction,
                "load": load[subset],
            }

    model_dir = output_dir / "models" / split_name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{representation_name}.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "ridge": model,
            "feature_set": feature_set,
            "fit_target": target_name,
            "best_alpha": alpha,
        },
        model_path,
    )
    prediction_dir = output_dir / "predictions" / split_name
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir / f"{representation_name}_test.npz"
    np.savez_compressed(prediction_path, **test_payload)
    details = {
        "model": representation_name,
        "feature_set": feature_set,
        "fit_target": target_name,
        "pca_components": pca_components,
        "best_alpha": alpha,
        "alpha_trials": trials,
        "preprocessing_seconds": preprocessing_seconds,
        "ridge_fit_seconds": fit_seconds,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    return rows, details


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--raw-array", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-name", default="grouped_load_family_seed42")
    parser.add_argument("--pca-components", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[1e-2, 1.0, 100.0],
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest_targets(args.manifest.resolve())
    split = np.load(args.split.resolve())
    indices = {
        subset: split[f"{subset}_raw_idx"].astype(np.int64) for subset in SUBSETS
    }
    raw = np.load(args.raw_array.resolve(), mmap_mode="r")
    sample_id = {subset: manifest["sample_id"][indices[subset]] for subset in SUBSETS}
    loads = {subset: manifest["load"][indices[subset]] for subset in SUBSETS}

    all_rows: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []
    feature_sets = ("all", "stress", "S22")
    target_names = ("K1", "K1_over_load")

    for target_name in target_names:
        normalized = target_name == "K1_over_load"
        target_full = (
            manifest["k1"] / manifest["load"] if normalized else manifest["k1"]
        )
        target = {subset: target_full[indices[subset]] for subset in SUBSETS}
        for feature_set in feature_sets:
            preprocessing_start = time.perf_counter()
            matrices = {
                subset: extract_features(
                    raw,
                    indices[subset],
                    feature_set,
                    manifest["load"],
                    normalized,
                )
                for subset in SUBSETS
            }
            scaler = fit_channel_scaler(matrices["train"])
            matrices = {
                subset: apply_channel_scaler(matrix, scaler)
                for subset, matrix in matrices.items()
            }
            preprocessing_seconds = time.perf_counter() - preprocessing_start

            base_name = f"raw_{feature_set}_ridge_{target_name}"
            rows, details = evaluate_feature_matrix(
                split_name=args.split_name,
                feature_set=feature_set,
                target_name=target_name,
                representation_name=base_name,
                x=matrices,
                target=target,
                load=loads,
                sample_id=sample_id,
                alphas=args.alphas,
                output_dir=output_dir,
                preprocessing_seconds=preprocessing_seconds,
                scaler=scaler,
            )
            all_rows.extend(rows)
            all_details.append(details)
            test_row = next(row for row in rows if row["evaluation_subset"] == "test")
            print(
                base_name,
                f"MAE={test_row['K1_MAE']:.6f}",
                f"RMSE={test_row['K1_RMSE']:.6f}",
                f"R2={test_row['K1_R2']:.8f}",
            )

            if feature_set == "all":
                pca_start = time.perf_counter()
                max_components = max(args.pca_components)
                pca = PCA(
                    n_components=max_components,
                    svd_solver="randomized",
                    iterated_power=3,
                    random_state=42,
                )
                pca.fit(matrices["train"])
                transformed = {
                    subset: pca.transform(matrix).astype(np.float32, copy=False)
                    for subset, matrix in matrices.items()
                }
                pca_seconds = time.perf_counter() - pca_start
                cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
                for component_count in args.pca_components:
                    pca_name = f"raw_pca{component_count}_ridge_{target_name}"
                    reduced = {
                        subset: matrix[:, :component_count]
                        for subset, matrix in transformed.items()
                    }
                    rows, details = evaluate_feature_matrix(
                        split_name=args.split_name,
                        feature_set="all",
                        target_name=target_name,
                        representation_name=pca_name,
                        x=reduced,
                        target=target,
                        load=loads,
                        sample_id=sample_id,
                        alphas=args.alphas,
                        output_dir=output_dir,
                        preprocessing_seconds=preprocessing_seconds + pca_seconds,
                        pca_components=component_count,
                        scaler=scaler,
                        pca=pca,
                    )
                    details["explained_variance_ratio_cumulative"] = float(
                        cumulative_variance[component_count - 1]
                    )
                    all_rows.extend(rows)
                    all_details.append(details)
                    test_row = next(
                        row for row in rows if row["evaluation_subset"] == "test"
                    )
                    print(
                        pca_name,
                        f"EV={cumulative_variance[component_count - 1]:.6f}",
                        f"MAE={test_row['K1_MAE']:.6f}",
                        f"RMSE={test_row['K1_RMSE']:.6f}",
                        f"R2={test_row['K1_R2']:.8f}",
                    )
                del transformed

            del matrices
            gc.collect()

    metrics_path = output_dir / "raw_pca_baseline_metrics.csv"
    write_csv(metrics_path, all_rows)
    run_path = output_dir / "raw_pca_baseline_run.json"
    with run_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "manifest": str(args.manifest.resolve()),
                "split": str(args.split.resolve()),
                "raw_array": str(args.raw_array.resolve()),
                "metrics_path": str(metrics_path),
                "models": all_details,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved run metadata: {run_path}")


if __name__ == "__main__":
    main()
