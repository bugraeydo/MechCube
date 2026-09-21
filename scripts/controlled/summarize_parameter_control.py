"""Summarize the fixed degree-3, load-normalized parameter-only control."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "parameter_control_summary.json"


def test_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        row
        for row in rows
        if row["evaluation_subset"] == "test"
        and row["degree"] == "3"
        and row["fit_target"] == "K1_over_load"
    ]


def metrics(row: dict[str, str]) -> dict[str, float]:
    return {
        "mae": float(row["K1_MAE"]),
        "rmse": float(row["K1_RMSE"]),
        "r2": float(row["K1_R2"]),
        "p95_absolute_error": float(row["K1_P95_abs_error"]),
        "p99_absolute_error": float(row["K1_P99_abs_error"]),
        "maximum_absolute_error": float(row["K1_max_abs_error"]),
        "p95_underprediction": float(row["K1_P95_underprediction"]),
        "bias": float(row["K1_bias"]),
    }


def macro(rows: list[dict[str, str]]) -> dict[str, float]:
    converted = [metrics(row) for row in rows]
    return {
        key: float(np.mean([item[key] for item in converted]))
        for key in converted[0]
    }


def main() -> None:
    confirmatory_rows = test_rows(
        RESULTS
        / "confirmatory_parameter_baselines"
        / "parameter_baseline_metrics.csv"
    )
    geometry_rows = test_rows(
        RESULTS
        / "geometry_logo_parameter_baselines"
        / "parameter_baseline_metrics.csv"
    )
    original_rows = test_rows(
        RESULTS / "parameter_baselines" / "parameter_baseline_metrics.csv"
    )
    angle_row = next(
        row for row in original_rows if row["split"] == "ood_angle_extrapolation"
    )

    confirmatory = json.loads(
        (
            RESULTS
            / "confirmatory_grouped_cv"
            / "confirmatory_grouped_cv_summary.json"
        ).read_text(encoding="utf-8")
    )
    geometry = json.loads(
        (
            RESULTS / "geometry_logo" / "geometry_logo_six_fold_summary.json"
        ).read_text(encoding="utf-8")
    )

    report = {
        "control_definition": {
            "features": [
                "geometry one-hot (EC, HC, IC)",
                "has_holes",
                "angle_deg / 75",
                "crack_length_mm / 20",
            ],
            "target": "K1 / load_mpa",
            "regressor": "degree-3 polynomial features followed by StandardScaler and Ridge",
            "selection": (
                "Ridge alpha selected on each fold's validation families; polynomial "
                "degree and load-normalized target fixed from the earlier grouped control"
            ),
            "excluded_inputs": [
                "stress fields",
                "strain fields",
                "decomposition coefficients",
                "sample/case identifier",
                "test-set statistics",
            ],
        },
        "confirmatory_five_fold": {
            "by_fold": {
                row["split"]: metrics(row) for row in confirmatory_rows
            },
            "fold_macro": macro(confirmatory_rows),
            "field_fold_macro_mae": {
                name: float(values["mae_mean"])
                for name, values in confirmatory["fold_macro"].items()
            },
        },
        "angle_extrapolation": {
            "parameter_only": metrics(angle_row),
        },
        "six_fold_held_out_geometry": {
            "by_fold": {row["split"]: metrics(row) for row in geometry_rows},
            "fold_macro": macro(geometry_rows),
            "field_fold_macro_mae": {
                name: float(values["mae_mean"])
                for name, values in geometry["fold_macro"].items()
            },
        },
        "interpretation": [
            (
                "Within the sampled design grid, geometry/angle/length parameters "
                "almost determine K1/load, so parameter-only interpolation is much "
                "easier than learning K1 from noisy nodal fields."
            ),
            (
                "The parameter-only advantage does not persist under held-out geometry; "
                "field representations contain transferable response information that "
                "the explicit design parameters alone cannot reconstruct."
            ),
            (
                "The decomposition claim should therefore concern compact field "
                "representation, sample efficiency and transfer—not universal superiority "
                "over a response-surface model on the same design grid."
            ),
        ],
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)
    print("confirmatory parameter MAE", report["confirmatory_five_fold"]["fold_macro"]["mae"])
    print("geometry OOD parameter MAE", report["six_fold_held_out_geometry"]["fold_macro"]["mae"])
    print("angle OOD parameter MAE", report["angle_extrapolation"]["parameter_only"]["mae"])


if __name__ == "__main__":
    main()
