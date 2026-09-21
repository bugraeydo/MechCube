from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


GEOMETRIES = ("EC", "HC", "IC")


def read_manifest(path: Path) -> dict[str, np.ndarray]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows.extend(csv.DictReader(handle))

    geometry = np.array([row["geometry"] for row in rows])
    one_hot = np.column_stack([geometry == value for value in GEOMETRIES]).astype(float)
    holes = np.array(
        [row["has_holes"].lower() == "true" for row in rows], dtype=float
    )[:, None]
    angle = np.array([float(row["angle_deg"]) for row in rows])[:, None]
    crack_length = np.array(
        [float(row["crack_length_mm"]) for row in rows]
    )[:, None]
    load = np.array([float(row["load_mpa"]) for row in rows])[:, None]
    k1 = np.array([float(row["K1_target"]) for row in rows])
    sample_id = np.array([row["sample_id"] for row in rows], dtype=str)

    normalized_common = np.column_stack(
        [
            one_hot,
            holes,
            angle[:, 0] / 75.0,
            crack_length[:, 0] / 20.0,
        ]
    )
    direct_features = np.column_stack(
        [normalized_common, load[:, 0] / 30.0]
    )
    return {
        "sample_id": sample_id,
        "direct_features": direct_features,
        "normalized_features": normalized_common,
        "load": load[:, 0],
        "k1": k1,
        "k1_over_load": k1 / load[:, 0],
    }


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residual = predicted - actual
    absolute = np.abs(residual)
    squared = residual**2
    denominator = np.maximum(np.abs(actual), 1.0)
    underprediction = np.maximum(actual - predicted, 0.0)
    value_range = float(actual.max() - actual.min())
    mean_abs_actual = float(np.mean(np.abs(actual)))
    return {
        "MSE": float(np.mean(squared)),
        "RMSE": float(np.sqrt(np.mean(squared))),
        "MAE": float(np.mean(absolute)),
        "R2": float(r2_score(actual, predicted)),
        "NMAE_range": float(np.mean(absolute) / value_range)
        if value_range
        else float("nan"),
        "NMAE_mean_abs": float(np.mean(absolute) / mean_abs_actual)
        if mean_abs_actual
        else float("nan"),
        "bounded_relative_MAE_pct": float(100.0 * np.mean(absolute / denominator)),
        "P50_abs_error": float(np.percentile(absolute, 50)),
        "P90_abs_error": float(np.percentile(absolute, 90)),
        "P95_abs_error": float(np.percentile(absolute, 95)),
        "P99_abs_error": float(np.percentile(absolute, 99)),
        "max_abs_error": float(absolute.max()),
        "P95_underprediction": float(np.percentile(underprediction, 95)),
        "bias": float(np.mean(residual)),
    }


def make_pipeline(degree: int, alpha: float) -> Pipeline:
    return Pipeline(
        [
            (
                "polynomial",
                PolynomialFeatures(degree=degree, include_bias=False),
            ),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def choose_alpha(
    degree: int,
    alphas: list[float],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, list[dict[str, float]]]:
    trials: list[dict[str, float]] = []
    for alpha in alphas:
        model = make_pipeline(degree, alpha)
        model.fit(x_train, y_train)
        prediction = model.predict(x_val)
        trials.append(
            {
                "alpha": alpha,
                "validation_MAE": float(mean_absolute_error(y_val, prediction)),
                "validation_RMSE": float(
                    np.sqrt(mean_squared_error(y_val, prediction))
                ),
            }
        )
    best = min(trials, key=lambda item: (item["validation_MAE"], item["alpha"]))
    return float(best["alpha"]), trials


def evaluate_model(
    split_name: str,
    degree: int,
    target_name: str,
    data: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    alphas: list[float],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    normalized_target = target_name == "K1_over_load"
    feature_key = "normalized_features" if normalized_target else "direct_features"
    x = data[feature_key]
    y_fit = data["k1_over_load"] if normalized_target else data["k1"]

    train_idx = indices["train"]
    val_idx = indices["val"]
    test_idx = indices["test"]
    start = time.perf_counter()
    best_alpha, trials = choose_alpha(
        degree,
        alphas,
        x[train_idx],
        y_fit[train_idx],
        x[val_idx],
        y_fit[val_idx],
    )
    model = make_pipeline(degree, best_alpha)
    model.fit(x[train_idx], y_fit[train_idx])
    fit_seconds = time.perf_counter() - start

    model_name = f"parameter_poly{degree}_ridge_{target_name}"
    rows: list[dict[str, Any]] = []
    prediction_payload: dict[str, np.ndarray] = {}
    for subset, subset_idx in (("val", val_idx), ("test", test_idx)):
        inference_start = time.perf_counter()
        fitted_prediction = model.predict(x[subset_idx])
        inference_seconds = time.perf_counter() - inference_start
        if normalized_target:
            k1_prediction = fitted_prediction * data["load"][subset_idx]
        else:
            k1_prediction = fitted_prediction
        k1_metrics = regression_metrics(data["k1"][subset_idx], k1_prediction)
        fitted_metrics = regression_metrics(y_fit[subset_idx], fitted_prediction)
        row: dict[str, Any] = {
            "split": split_name,
            "model": model_name,
            "degree": degree,
            "fit_target": target_name,
            "evaluation_subset": subset,
            "best_alpha": best_alpha,
            "train_rows": len(train_idx),
            "evaluation_rows": len(subset_idx),
            "fit_seconds": fit_seconds,
            "inference_seconds": inference_seconds,
            **{f"K1_{key}": value for key, value in k1_metrics.items()},
            **{f"fit_target_{key}": value for key, value in fitted_metrics.items()},
        }
        rows.append(row)
        if subset == "test":
            prediction_payload = {
                "sample_id": data["sample_id"][subset_idx],
                "raw_index": subset_idx,
                "K1_actual": data["k1"][subset_idx],
                "K1_predicted": k1_prediction,
                "fit_target_actual": y_fit[subset_idx],
                "fit_target_predicted": fitted_prediction,
                "load": data["load"][subset_idx],
            }

    model_path = output_dir / "models" / split_name / f"{model_name}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    prediction_path = (
        output_dir / "predictions" / split_name / f"{model_name}_test.npz"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, **prediction_payload)

    details = {
        "split": split_name,
        "model": model_name,
        "best_alpha": best_alpha,
        "alpha_trials": trials,
        "fit_seconds": fit_seconds,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    return rows, details


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split-names",
        nargs="+",
        default=[
            "iid_stratified_seed42",
            "grouped_load_family_seed42",
            "ood_angle_extrapolation",
        ],
    )
    parser.add_argument("--degrees", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[1e-6, 1e-4, 1e-2, 1.0, 100.0],
    )
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    splits_dir = args.splits_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = read_manifest(manifest)
    all_rows: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []

    for split_name in args.split_names:
        split = np.load(splits_dir / f"{split_name}.npz")
        indices = {
            subset: split[f"{subset}_raw_idx"].astype(np.int64)
            for subset in ("train", "val", "test")
        }
        for degree in args.degrees:
            for target_name in ("K1", "K1_over_load"):
                rows, details = evaluate_model(
                    split_name,
                    degree,
                    target_name,
                    data,
                    indices,
                    args.alphas,
                    output_dir,
                )
                all_rows.extend(rows)
                all_details.append(details)
                test_row = next(
                    row for row in rows if row["evaluation_subset"] == "test"
                )
                print(
                    split_name,
                    details["model"],
                    f"alpha={details['best_alpha']}",
                    f"MAE={test_row['K1_MAE']:.6f}",
                    f"RMSE={test_row['K1_RMSE']:.6f}",
                    f"R2={test_row['K1_R2']:.8f}",
                )

    results_path = output_dir / "parameter_baseline_metrics.csv"
    write_results_csv(results_path, all_rows)
    summary = {
        "manifest": str(manifest),
        "splits_dir": str(splits_dir),
        "results_path": str(results_path),
        "model_count": len(all_details),
        "metric_row_count": len(all_rows),
        "models": all_details,
    }
    summary_path = output_dir / "parameter_baseline_run.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"Saved metrics: {results_path}")
    print(f"Saved run metadata: {summary_path}")


if __name__ == "__main__":
    main()
