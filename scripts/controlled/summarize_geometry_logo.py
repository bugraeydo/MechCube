"""Summarize six leave-one-geometry-stratum-out compact Ridge folds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "geometry_logo"
OUTPUT = RESULTS / "geometry_logo_six_fold_summary.json"
FOLDS = (
    "noholes_ec",
    "noholes_hc",
    "noholes_ic",
    "holes_ec",
    "holes_hc",
    "holes_ic",
)
METHOD_KEYS = {
    "Raw-660": None,
    "Tucker-120": "shared_tucker_120_K1_predicted",
    "Tucker-240": "shared_tucker_240_K1_predicted",
    "HDMR-240": "hdmr_240_K1_predicted",
    "PCA-240": "flat_pca_240_K1_predicted",
    "EMPR-240": "empr_240_K1_predicted",
}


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
    }


def main() -> None:
    by_fold: dict[str, object] = {}
    absolute_errors: dict[str, list[np.ndarray]] = {
        method: [] for method in METHOD_KEYS
    }
    actual_all = []
    predicted_all = {method: [] for method in METHOD_KEYS}
    family_errors_by_fold: dict[str, dict[str, np.ndarray]] = {}

    for fold in FOLDS:
        raw = np.load(RESULTS / f"raw660_{fold}.npz")
        compact = np.load(RESULTS / f"compact_four_{fold}.npz")
        if not np.array_equal(raw["sample_id"], compact["sample_id"]):
            raise RuntimeError(f"{fold}: sample order mismatch")
        actual = raw["K1_actual"].astype(np.float64)
        if not np.array_equal(actual, compact["K1_actual"].astype(np.float64)):
            raise RuntimeError(f"{fold}: target mismatch")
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
        by_fold[fold] = {
            "sample_count": int(len(actual)),
            "family_count": int(len(families)),
            "methods": {
                method: metrics(actual, predicted)
                for method, predicted in predictions.items()
            },
        }
        family_errors_by_fold[fold] = {}
        for method, predicted in predictions.items():
            absolute = np.abs(predicted - actual)
            absolute_errors[method].append(absolute)
            predicted_all[method].append(predicted)
            family_errors_by_fold[fold][method] = np.asarray(
                [absolute[family == value].mean() for value in families]
            )
        actual_all.append(actual)

    actual_concat = np.concatenate(actual_all)
    pooled = {
        method: metrics(actual_concat, np.concatenate(predicted_all[method]))
        for method in METHOD_KEYS
    }
    fold_macro = {
        method: {
            "mae_mean": float(
                np.mean(
                    [by_fold[fold]["methods"][method]["mae"] for fold in FOLDS]
                )
            ),
            "mae_sample_sd": float(
                np.std(
                    [by_fold[fold]["methods"][method]["mae"] for fold in FOLDS],
                    ddof=1,
                )
            ),
        }
        for method in METHOD_KEYS
    }

    rng = np.random.default_rng(20260730)
    comparisons = {}
    for method in list(METHOD_KEYS)[1:]:
        draws = np.empty(20_000, dtype=np.float64)
        observed = []
        for fold in FOLDS:
            difference = (
                family_errors_by_fold[fold][method]
                - family_errors_by_fold[fold]["Raw-660"]
            )
            observed.append(float(difference.mean()))
        for replicate in range(len(draws)):
            selected_folds = rng.integers(0, len(FOLDS), len(FOLDS))
            values = []
            for fold_index in selected_folds:
                fold = FOLDS[int(fold_index)]
                difference = (
                    family_errors_by_fold[fold][method]
                    - family_errors_by_fold[fold]["Raw-660"]
                )
                chosen = rng.integers(0, len(difference), len(difference))
                values.append(float(difference[chosen].mean()))
            draws[replicate] = np.mean(values)
        comparisons[f"{method}_minus_Raw-660"] = {
            "fold_family_macro_difference": float(np.mean(observed)),
            "difference_by_fold": dict(zip(FOLDS, observed)),
            "hierarchical_95pct_CI": np.quantile(
                draws, [0.025, 0.975]
            ).astype(float).tolist(),
            "probability_difference_le_zero": float(np.mean(draws <= 0.0)),
            "resampling_units": ["geometry_stratum_fold", "load_family"],
        }

    report = {
        "experiment": "six-fold leave-one-geometry-stratum-out",
        "methods": list(METHOD_KEYS),
        "folds": list(FOLDS),
        "by_fold": by_fold,
        "pooled_out_of_fold": pooled,
        "fold_macro": fold_macro,
        "paired_hierarchical_bootstrap": comparisons,
        "interpretation_constraint": (
            "Each geometry stratum is a distinct domain; primary aggregate is "
            "the equally weighted fold macro, with pooled metrics secondary."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"fold_macro": fold_macro, "comparisons": comparisons}, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
