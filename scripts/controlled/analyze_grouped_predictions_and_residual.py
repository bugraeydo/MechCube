from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SEEDS = (11, 22, 42)


def prediction_paths(results: Path) -> dict[str, dict[int, Path]]:
    return {
        "Raw matched": {
            seed: results
            / f"raw_strided_matched_position_seed{seed}"
            / f"raw_strided_matched_seed{seed}_test.npz"
            for seed in SEEDS
        },
        "HDMR + g123": {
            seed: results
            / f"hdmr_strided_residual_bottleneck_seed{seed}"
            / f"hdmr_strided_residual_bottleneck_seed{seed}_test.npz"
            for seed in SEEDS
        },
        "HDMR order-2": {
            seed: results
            / f"hdmr_order2_strided_multibranch_seed{seed}"
            / f"hdmr_order2_strided_multibranch_seed{seed}_test.npz"
            for seed in SEEDS
        },
        "Natural Tucker (7,6,4)": {
            seed: results
            / f"natural_tucker_rank_7_6_4_seed{seed}"
            / f"natural_tucker_rank_7_6_4_seed{seed}_test.npz"
            for seed in SEEDS
        },
        "EMPR-DAS (invalid/superseded pipeline)": {
            42: results
            / "hdmrlib_empr_das_seed42"
            / "combined"
            / "tucker_cnn_seed42_test.npz"
        },
    }


def load_assignments(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["sample_id"]: row for row in csv.DictReader(handle)}


def tail_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    signed = predicted.astype(np.float64) - actual.astype(np.float64)
    absolute = np.abs(signed)
    under = -signed
    ss_res = float(np.sum(signed**2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "MAE": float(absolute.mean()),
        "RMSE": float(np.sqrt(np.mean(signed**2))),
        "R2": float(1.0 - ss_res / ss_tot),
        "P90_absolute_error": float(np.quantile(absolute, 0.90)),
        "P95_absolute_error": float(np.quantile(absolute, 0.95)),
        "P99_absolute_error": float(np.quantile(absolute, 0.99)),
        "maximum_absolute_error": float(absolute.max()),
        "maximum_underprediction": float(under.max()),
        "maximum_overprediction": float(signed.max()),
        "signed_bias_pred_minus_actual": float(signed.mean()),
        "underprediction_rate_pct": float(100.0 * np.mean(signed < 0.0)),
    }


def mean_sd(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = records[0].keys()
    return {
        key: {
            "mean": float(np.mean([record[key] for record in records])),
            "sample_sd": (
                float(np.std([record[key] for record in records], ddof=1))
                if len(records) > 1
                else 0.0
            ),
        }
        for key in keys
    }


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def correlation(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]),
    }


def hdmr_residual_audit(
    raw_path: Path,
    raw_indices: np.ndarray,
    loads: np.ndarray,
    chunk_size: int,
) -> tuple[dict[str, float], np.ndarray]:
    raw = np.load(raw_path, mmap_mode="r")
    numerator = 0.0
    denominator = 0.0
    order2_numerator = 0.0
    maximum = 0.0
    residual_rms = np.empty(len(raw_indices), dtype=np.float64)

    for start in range(0, len(raw_indices), chunk_size):
        stop = min(start + chunk_size, len(raw_indices))
        tensor = np.asarray(raw[raw_indices[start:stop]], dtype=np.float32)
        tensor = tensor.reshape(-1, 11, 10, 6)
        tensor /= loads[start:stop, None, None, None]

        g0_64 = tensor.mean(axis=(1, 2, 3), dtype=np.float64)
        g1_64 = tensor.mean(axis=(2, 3), dtype=np.float64) - g0_64[:, None]
        g2_64 = tensor.mean(axis=(1, 3), dtype=np.float64) - g0_64[:, None]
        g3_64 = tensor.mean(axis=(1, 2), dtype=np.float64) - g0_64[:, None]
        g12_64 = (
            tensor.mean(axis=3, dtype=np.float64)
            - g0_64[:, None, None]
            - g1_64[:, :, None]
            - g2_64[:, None, :]
        )
        g13_64 = (
            tensor.mean(axis=2, dtype=np.float64)
            - g0_64[:, None, None]
            - g1_64[:, :, None]
            - g3_64[:, None, :]
        )
        g23_64 = (
            tensor.mean(axis=1, dtype=np.float64)
            - g0_64[:, None, None]
            - g2_64[:, :, None]
            - g3_64[:, None, :]
        )
        order2_64 = (
            g0_64[:, None, None, None]
            + g1_64[:, :, None, None]
            + g2_64[:, None, :, None]
            + g3_64[:, None, None, :]
            + g12_64[:, :, :, None]
            + g13_64[:, :, None, :]
            + g23_64[:, None, :, :]
        )
        g123 = (tensor.astype(np.float64) - order2_64).astype(np.float32)

        # Reproduce the model's float32 component storage and reconstruction.
        reconstruction = (
            g0_64.astype(np.float32)[:, None, None, None]
            + g1_64.astype(np.float32)[:, :, None, None]
            + g2_64.astype(np.float32)[:, None, :, None]
            + g3_64.astype(np.float32)[:, None, None, :]
            + g12_64.astype(np.float32)[:, :, :, None]
            + g13_64.astype(np.float32)[:, :, None, :]
            + g23_64.astype(np.float32)[:, None, :, :]
            + g123
        )
        difference = reconstruction.astype(np.float64) - tensor.astype(np.float64)
        numerator += float(np.sum(difference**2))
        denominator += float(np.sum(tensor.astype(np.float64) ** 2))
        order2_numerator += float(np.sum(g123.astype(np.float64) ** 2))
        maximum = max(maximum, float(np.max(np.abs(difference))))
        residual_rms[start:stop] = np.sqrt(
            np.mean(g123.astype(np.float64) ** 2, axis=(1, 2, 3))
        )

    return (
        {
            "sample_count": int(len(raw_indices)),
            "float32_full_HDMR_relative_reconstruction_error": float(
                np.sqrt(numerator / denominator)
            ),
            "float32_full_HDMR_maximum_absolute_reconstruction_error": maximum,
            "order2_relative_residual_norm": float(
                np.sqrt(order2_numerator / denominator)
            ),
            "g123_RMS_mean": float(residual_rms.mean()),
            "g123_RMS_P95": float(np.quantile(residual_rms, 0.95)),
        },
        residual_rms,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--raw-array", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subgroup-csv", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()

    assignments = load_assignments(args.assignments.resolve())
    paths = prediction_paths(args.results.resolve())
    loaded: dict[str, dict[int, dict[str, np.ndarray]]] = defaultdict(dict)
    reference_ids: np.ndarray | None = None
    reference_actual: np.ndarray | None = None

    for model, seed_paths in paths.items():
        for seed, path in seed_paths.items():
            source = np.load(path)
            record = {key: source[key] for key in source.files}
            ids = record["sample_id"].astype(str)
            actual = record["K1_actual"].astype(np.float64)
            if reference_ids is None:
                reference_ids = ids
                reference_actual = actual
            elif not np.array_equal(ids, reference_ids):
                raise RuntimeError(f"{model} seed {seed}: sample IDs differ.")
            elif not np.array_equal(actual, reference_actual):
                raise RuntimeError(f"{model} seed {seed}: actual targets differ.")
            loaded[model][seed] = record

    assert reference_ids is not None
    assert reference_actual is not None
    rows = [assignments[sample_id] for sample_id in reference_ids]
    raw_indices = np.array([int(row["raw_index"]) for row in rows], dtype=np.int64)
    loads = loaded["Raw matched"][42]["load"].astype(np.float32)

    output: dict[str, Any] = {
        "protocol": "grouped_load_family_seed42, physical K1 scale",
        "tail_risk_by_model": {},
    }
    for model, seed_records in loaded.items():
        metrics_by_seed = {
            str(seed): tail_metrics(
                record["K1_actual"], record["K1_predicted"]
            )
            for seed, record in seed_records.items()
        }
        output["tail_risk_by_model"][model] = {
            "training_seed_count": len(seed_records),
            "metrics_by_seed": metrics_by_seed,
            "mean_and_sample_sd": mean_sd(list(metrics_by_seed.values())),
        }

    output["raw_hdmr_error_correlation"] = {}
    for seed in SEEDS:
        raw_error = (
            loaded["Raw matched"][seed]["K1_predicted"].astype(np.float64)
            - reference_actual
        )
        hdmr_error = (
            loaded["HDMR + g123"][seed]["K1_predicted"].astype(np.float64)
            - reference_actual
        )
        output["raw_hdmr_error_correlation"][str(seed)] = {
            "signed_error": correlation(raw_error, hdmr_error),
            "absolute_error": correlation(np.abs(raw_error), np.abs(hdmr_error)),
        }

    output["seed_prediction_disagreement"] = {}
    for model in ("Raw matched", "HDMR + g123", "HDMR order-2", "Natural Tucker (7,6,4)"):
        prediction_matrix = np.stack(
            [
                loaded[model][seed]["K1_predicted"].astype(np.float64)
                for seed in SEEDS
            ],
            axis=0,
        )
        per_sample_sd = prediction_matrix.std(axis=0, ddof=1)
        output["seed_prediction_disagreement"][model] = {
            "mean_sample_prediction_sd": float(per_sample_sd.mean()),
            "median_sample_prediction_sd": float(np.median(per_sample_sd)),
            "P95_sample_prediction_sd": float(np.quantile(per_sample_sd, 0.95)),
            "P99_sample_prediction_sd": float(np.quantile(per_sample_sd, 0.99)),
            "maximum_sample_prediction_sd": float(per_sample_sd.max()),
        }
    output["seed_prediction_disagreement"][
        "EMPR-DAS (invalid/superseded pipeline)"
    ] = {
        "status": "not estimable: only seed 42 is available"
    }

    reconstruction, residual_rms = hdmr_residual_audit(
        args.raw_array.resolve(), raw_indices, loads, args.chunk_size
    )
    output["hdmr_reconstruction_audit"] = reconstruction

    raw_abs = np.mean(
        np.stack(
            [
                np.abs(
                    loaded["Raw matched"][seed]["K1_predicted"].astype(np.float64)
                    - reference_actual
                )
                for seed in SEEDS
            ]
        ),
        axis=0,
    )
    residual_abs = np.mean(
        np.stack(
            [
                np.abs(
                    loaded["HDMR + g123"][seed]["K1_predicted"].astype(np.float64)
                    - reference_actual
                )
                for seed in SEEDS
            ]
        ),
        axis=0,
    )
    order2_abs = np.mean(
        np.stack(
            [
                np.abs(
                    loaded["HDMR order-2"][seed]["K1_predicted"].astype(np.float64)
                    - reference_actual
                )
                for seed in SEEDS
            ]
        ),
        axis=0,
    )
    output["g123_norm_relationships"] = {
        "positive_gain_definition": "baseline absolute error minus HDMR+g123 absolute error",
        "gain_vs_raw": correlation(residual_rms, raw_abs - residual_abs),
        "gain_vs_order2": correlation(residual_rms, order2_abs - residual_abs),
    }

    decile = np.minimum(
        np.floor(rankdata(residual_rms) * 10.0 / len(residual_rms)).astype(int),
        9,
    )
    output["g123_norm_deciles"] = []
    for index in range(10):
        selected = decile == index
        output["g123_norm_deciles"].append(
            {
                "decile": index + 1,
                "count": int(selected.sum()),
                "g123_RMS_mean": float(residual_rms[selected].mean()),
                "HDMR_gain_vs_raw_MAE": float(
                    (raw_abs[selected] - residual_abs[selected]).mean()
                ),
                "HDMR_gain_vs_order2_MAE": float(
                    (order2_abs[selected] - residual_abs[selected]).mean()
                ),
            }
        )

    subgroup_rows: list[dict[str, Any]] = []
    grouping_fields = ("stratum", "angle_deg", "crack_length_mm")
    for field in grouping_fields:
        values = np.array([row[field] for row in rows], dtype=str)
        for value in sorted(set(values)):
            selected = values == value
            for model, seed_records in loaded.items():
                seed_metrics = [
                    tail_metrics(
                        record["K1_actual"][selected],
                        record["K1_predicted"][selected],
                    )
                    for record in seed_records.values()
                ]
                summary = mean_sd(seed_metrics)
                subgroup_rows.append(
                    {
                        "group_field": field,
                        "group_value": value,
                        "model": model,
                        "training_seed_count": len(seed_records),
                        "sample_count": int(selected.sum()),
                        "MAE_mean": summary["MAE"]["mean"],
                        "RMSE_mean": summary["RMSE"]["mean"],
                        "P95_absolute_error_mean": summary[
                            "P95_absolute_error"
                        ]["mean"],
                        "P99_absolute_error_mean": summary[
                            "P99_absolute_error"
                        ]["mean"],
                        "signed_bias_mean": summary[
                            "signed_bias_pred_minus_actual"
                        ]["mean"],
                        "underprediction_rate_pct_mean": summary[
                            "underprediction_rate_pct"
                        ]["mean"],
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    args.subgroup_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.subgroup_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(subgroup_rows[0]))
        writer.writeheader()
        writer.writerows(subgroup_rows)

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
