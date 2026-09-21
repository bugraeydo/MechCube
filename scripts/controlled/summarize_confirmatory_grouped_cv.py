"""Locked five-fold grouped-CV summary with hierarchical inference and Holm."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "confirmatory_grouped_cv"
OUTPUT = RESULTS / "confirmatory_grouped_cv_summary.json"
FOLDS = tuple(range(5))
METHOD_KEYS = {
    "Raw-660": None,
    "Tucker-120": "shared_tucker_120_K1_predicted",
    "Tucker-240": "shared_tucker_240_K1_predicted",
    "HDMR-240": "hdmr_240_K1_predicted",
    "PCA-240": "flat_pca_240_K1_predicted",
    "EMPR-240": "empr_240_K1_predicted",
}
PRIMARY = (
    ("Tucker-240", "Raw-660"),
    ("HDMR-240", "Raw-660"),
    ("PCA-240", "Tucker-240"),
)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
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
        "maximum_absolute_error": float(absolute.max()),
        "p95_underprediction": float(
            np.quantile(np.maximum(actual - predicted, 0.0), 0.95)
        ),
        "underprediction_rate": float(np.mean(predicted < actual)),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for rank, key in enumerate(ordered):
        value = min(1.0, (count - rank) * p_values[key])
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def main() -> None:
    by_fold = {}
    family_error = {}
    all_actual = []
    all_predicted = {method: [] for method in METHOD_KEYS}
    all_sample_id = []
    for fold in FOLDS:
        raw = np.load(RESULTS / f"raw660_fold{fold}.npz")
        compact = np.load(RESULTS / f"compact_four_fold{fold}.npz")
        if not np.array_equal(raw["sample_id"], compact["sample_id"]):
            raise RuntimeError(f"fold {fold}: sample order mismatch")
        actual = raw["K1_actual"].astype(np.float64)
        family = raw["load_family_id"].astype(str)
        families = np.unique(family)
        predictions = {
            "Raw-660": raw["K1_predicted"].astype(np.float64),
            **{
                method: compact[key].astype(np.float64)
                for method, key in METHOD_KEYS.items()
                if key is not None
            },
        }
        by_fold[str(fold)] = {
            "sample_count": int(len(actual)),
            "family_count": int(len(families)),
            "methods": {
                method: metrics(actual, predicted)
                for method, predicted in predictions.items()
            },
        }
        family_error[fold] = {
            method: np.asarray(
                [
                    np.abs(predicted[family == value] - actual[family == value]).mean()
                    for value in families
                ]
            )
            for method, predicted in predictions.items()
        }
        all_actual.append(actual)
        all_sample_id.append(raw["sample_id"].astype(str))
        for method, predicted in predictions.items():
            all_predicted[method].append(predicted)

    actual = np.concatenate(all_actual)
    sample_id = np.concatenate(all_sample_id)
    if len(np.unique(sample_id)) != len(sample_id):
        raise RuntimeError("Outer test folds are not disjoint.")
    pooled = {
        method: metrics(actual, np.concatenate(values))
        for method, values in all_predicted.items()
    }
    fold_macro = {
        method: {
            "mae_mean": float(
                np.mean(
                    [by_fold[str(fold)]["methods"][method]["mae"] for fold in FOLDS]
                )
            ),
            "mae_sample_sd": float(
                np.std(
                    [by_fold[str(fold)]["methods"][method]["mae"] for fold in FOLDS],
                    ddof=1,
                )
            ),
        }
        for method in METHOD_KEYS
    }

    rng = np.random.default_rng(20260730)
    comparisons = {}
    raw_p = {}
    for first, second in PRIMARY:
        key = f"{first}_minus_{second}"
        observed_by_fold = [
            float((family_error[fold][first] - family_error[fold][second]).mean())
            for fold in FOLDS
        ]
        draws = np.empty(20_000, dtype=np.float64)
        for replicate in range(len(draws)):
            selected_folds = rng.integers(0, len(FOLDS), len(FOLDS))
            values = []
            for fold_index in selected_folds:
                fold = FOLDS[int(fold_index)]
                difference = (
                    family_error[fold][first] - family_error[fold][second]
                )
                selected_families = rng.integers(
                    0, len(difference), len(difference)
                )
                values.append(float(difference[selected_families].mean()))
            draws[replicate] = np.mean(values)
        probability_le_zero = float(np.mean(draws <= 0.0))
        raw_p[key] = min(
            1.0, 2.0 * min(probability_le_zero, 1.0 - probability_le_zero)
        )
        comparisons[key] = {
            "difference_definition": f"{first} family-MAE minus {second}",
            "observed_fold_family_macro_difference": float(
                np.mean(observed_by_fold)
            ),
            "difference_by_fold": observed_by_fold,
            "hierarchical_95pct_CI": np.quantile(
                draws, [0.025, 0.975]
            ).astype(float).tolist(),
            "probability_difference_le_zero": probability_le_zero,
            "two_sided_bootstrap_p": raw_p[key],
        }
    adjusted = holm_adjust(raw_p)
    for key, value in adjusted.items():
        comparisons[key]["holm_adjusted_p"] = value

    report = {
        "experiment": "confirmatory grouped load-family five-fold CV",
        "protocol": str(
            ROOT / "experiment_protocol_confirmatory_grouped_cv.json"
        ),
        "outer_test_samples_are_disjoint_and_cover_dataset": bool(
            len(sample_id) == 122_339
        ),
        "by_fold": by_fold,
        "pooled_out_of_fold": pooled,
        "fold_macro": fold_macro,
        "primary_comparisons": comparisons,
        "caveat": (
            "This is a prospectively specified resampling confirmation on the "
            "existing dataset, not an external untouched dataset."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"fold_macro": fold_macro, "primary": comparisons}, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
