"""Safety-tail and physical subgroup audit of confirmatory OOF predictions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from run_shared_tucker_core_pareto import MANIFEST_PATH, ROOT, read_manifest


RESULTS = ROOT / "results" / "confirmatory_grouped_cv"
OUTPUT = RESULTS / "confirmatory_safety_and_physical_subgroups.json"
WORST_CSV = RESULTS / "confirmatory_worst_cases.csv"
METHOD_KEYS = {
    "Raw-660": None,
    "Tucker-120": "shared_tucker_120_K1_predicted",
    "Tucker-240": "shared_tucker_240_K1_predicted",
    "HDMR-240": "hdmr_240_K1_predicted",
    "PCA-240": "flat_pca_240_K1_predicted",
    "EMPR-240": "empr_240_K1_predicted",
}


def basic_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    absolute = np.abs(error)
    under = np.maximum(actual - predicted, 0.0)
    over = np.maximum(predicted - actual, 0.0)
    return {
        "count": int(len(actual)),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "p95_absolute_error": float(np.quantile(absolute, 0.95)),
        "p99_absolute_error": float(np.quantile(absolute, 0.99)),
        "p95_underprediction": float(np.quantile(under, 0.95)),
        "p99_underprediction": float(np.quantile(under, 0.99)),
        "maximum_underprediction": float(under.max()),
        "maximum_overprediction": float(over.max()),
        "underprediction_rate": float(np.mean(error < 0.0)),
    }


def main() -> None:
    manifest = read_manifest(MANIFEST_PATH)
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    angle_all = np.asarray(
        [float(row["angle_deg"]) for row in manifest_rows]
    )
    length_all = np.asarray(
        [float(row["crack_length_mm"]) for row in manifest_rows]
    )
    crack_tip_all = np.asarray(
        [row["crack_tip"] for row in manifest_rows], dtype=str
    )
    contour_all = np.asarray(
        [
            [
                float(row[f"K1_contour_{number}"])
                for number in range(1, 5)
            ]
            for row in manifest_rows
        ],
        dtype=np.float64,
    )
    manifest_index = {
        str(sample_id): index
        for index, sample_id in enumerate(manifest["sample_id"])
    }
    sample_ids = []
    actual_parts = []
    predicted_parts = {method: [] for method in METHOD_KEYS}
    outer_fold = []
    for fold in range(5):
        raw = np.load(RESULTS / f"raw660_fold{fold}.npz")
        compact = np.load(RESULTS / f"compact_four_fold{fold}.npz")
        if not np.array_equal(raw["sample_id"], compact["sample_id"]):
            raise RuntimeError(f"fold {fold}: sample order mismatch")
        sample_ids.append(raw["sample_id"].astype(str))
        actual_parts.append(raw["K1_actual"].astype(np.float64))
        outer_fold.append(np.full(len(raw["sample_id"]), fold, dtype=np.int8))
        predicted_parts["Raw-660"].append(
            raw["K1_predicted"].astype(np.float64)
        )
        for method, key in METHOD_KEYS.items():
            if key is not None:
                predicted_parts[method].append(
                    compact[key].astype(np.float64)
                )

    sample_id = np.concatenate(sample_ids)
    actual = np.concatenate(actual_parts)
    folds = np.concatenate(outer_fold)
    predictions = {
        method: np.concatenate(parts)
        for method, parts in predicted_parts.items()
    }
    indices = np.asarray([manifest_index[value] for value in sample_id])
    if len(np.unique(sample_id)) != len(sample_id):
        raise RuntimeError("Confirmatory OOF sample IDs are not unique.")

    holes = manifest["has_holes"][indices]
    geometry = manifest["geometry"][indices].astype(str)
    geometry_stratum = np.asarray(
        [
            ("Holes_" if has_holes else "NoHoles_") + geom
            for has_holes, geom in zip(holes, geometry)
        ]
    )
    angle = angle_all[indices]
    length = length_all[indices]
    crack_tip = crack_tip_all[indices]
    load = manifest["load_mpa"][indices]
    family = manifest["load_family_id"][indices].astype(str)
    contours = contour_all[indices]

    report: dict[str, object] = {
        "experiment": "confirmatory OOF safety-tail and physical subgroup audit",
        "sample_count": int(len(actual)),
        "methods": {},
        "subgroups": {},
    }
    worst_rows: list[dict[str, object]] = []
    for method, predicted in predictions.items():
        error = predicted - actual
        under = actual - predicted
        absolute = np.abs(error)
        worst_under_indices = np.argsort(under)[::-1][:20]
        worst_absolute_indices = np.argsort(absolute)[::-1][:20]
        method_worst = {}
        for label, selected in (
            ("underprediction", worst_under_indices),
            ("absolute_error", worst_absolute_indices),
        ):
            entries = []
            for rank, position in enumerate(selected, start=1):
                item = {
                    "rank": rank,
                    "sample_id": sample_id[position],
                    "load_family_id": family[position],
                    "outer_fold": int(folds[position]),
                    "geometry_stratum": geometry_stratum[position],
                    "geometry": geometry[position],
                    "has_holes": bool(holes[position]),
                    "angle_deg": float(angle[position]),
                    "crack_length_mm": float(length[position]),
                    "crack_tip": crack_tip[position],
                    "load_mpa": float(load[position]),
                    "K1_actual": float(actual[position]),
                    "K1_predicted": float(predicted[position]),
                    "signed_error_predicted_minus_actual": float(error[position]),
                    "absolute_error": float(absolute[position]),
                    "underprediction": float(max(under[position], 0.0)),
                    "K1_contours": contours[position].astype(float).tolist(),
                    "contour_range": float(np.ptp(contours[position])),
                    "contour_std": float(np.std(contours[position])),
                }
                entries.append(item)
                worst_rows.append({"method": method, "kind": label, **item})
            method_worst[label] = entries
        report["methods"][method] = {
            "tail_metrics": basic_metrics(actual, predicted),
            "worst_cases": method_worst,
        }

    group_definitions = {
        "geometry_stratum": geometry_stratum,
        "geometry": geometry,
        "angle_deg": angle.astype(str),
        "crack_length_mm": length.astype(str),
        "crack_tip": crack_tip,
        "holes": np.where(holes, "Holes", "NoHoles"),
        "geometry_x_angle": np.char.add(
            np.char.add(geometry_stratum.astype(str), "_angle"),
            angle.astype(str),
        ),
        "geometry_x_length": np.char.add(
            np.char.add(geometry_stratum.astype(str), "_length"),
            length.astype(str),
        ),
    }
    for group_name, values in group_definitions.items():
        group_report = {}
        for value in np.unique(values):
            mask = values == value
            group_report[str(value)] = {
                "sample_count": int(mask.sum()),
                "family_count": int(len(np.unique(family[mask]))),
                "methods": {
                    method: basic_metrics(actual[mask], predicted[mask])
                    for method, predicted in predictions.items()
                },
            }
        report["subgroups"][group_name] = group_report

    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with WORST_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(worst_rows[0]))
        writer.writeheader()
        writer.writerows(worst_rows)
    print(OUTPUT)
    print(WORST_CSV)
    for method in ("Raw-660", "Tucker-240", "HDMR-240"):
        item = report["methods"][method]["tail_metrics"]
        worst = report["methods"][method]["worst_cases"]["underprediction"][0]
        print(
            f"{method}: P99_under={item['p99_underprediction']:.3f} "
            f"max_under={item['maximum_underprediction']:.3f} "
            f"worst={worst['geometry_stratum']}/angle{worst['angle_deg']}/"
            f"L{worst['crack_length_mm']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
