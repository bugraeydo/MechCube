from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SAMPLE_RE = re.compile(
    r"^(?:Data_)?(?P<holes>Holes_)?(?P<geometry>EC|HC|IC)"
    r"_angle(?P<angle>\d+)_load(?P<load>\d+)_length(?P<length>\d+)"
    r"(?:_(?P<tip>LeftCircle|RightCircle))?"
    r"(?:_g(?:12|13|23)(?:_tucker|_cp)?)?$"
)


def parse_sample_name(name: str, force_holes: bool | None = None) -> dict[str, Any]:
    stem = Path(name).stem
    if stem.startswith("Job_"):
        stem = stem[4:]
    match = SAMPLE_RE.match(stem)
    if not match:
        raise ValueError(f"Naming protocol could not be parsed: {name}")

    geometry = match.group("geometry")
    has_holes = bool(match.group("holes"))
    if force_holes is not None:
        has_holes = force_holes
    tip = match.group("tip") or ("LeftCircle" if geometry == "IC" else "single")
    angle = int(match.group("angle"))
    load = int(match.group("load"))
    crack_length = int(match.group("length"))
    hole_token = "Holes" if has_holes else "NoHoles"

    sample_id = (
        f"{hole_token}_{geometry}_angle{angle}_load{load}_"
        f"length{crack_length}_{tip}"
    )
    load_family_id = (
        f"{hole_token}_{geometry}_angle{angle}_length{crack_length}_{tip}"
    )
    case_id = (
        f"{'Holes_' if has_holes else ''}{geometry}_angle{angle}_"
        f"load{load}_length{crack_length}"
        f"{'_' + tip if tip != 'single' else ''}"
    )
    return {
        "sample_id": sample_id,
        "load_family_id": load_family_id,
        "case_id": case_id,
        "geometry": geometry,
        "has_holes": has_holes,
        "angle_deg": angle,
        "load_mpa": load,
        "crack_length_mm": crack_length,
        "crack_tip": tip,
    }


def glob_in_native_order(directory: Path, pattern: str) -> list[Path]:
    return [Path(path) for path in glob.glob(str(directory / pattern))]


def load_k1_file(path: Path, force_holes: bool) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw in enumerate(handle, start=1):
            parts = raw.split()
            if not parts or "K1:" not in parts:
                continue
            try:
                parsed = parse_sample_name(parts[0], force_holes=force_holes)
            except ValueError:
                continue
            k1_index = parts.index("K1:")
            values: list[float] = []
            for token in parts[k1_index + 1 :]:
                try:
                    values.append(float(token))
                except ValueError:
                    continue
                if len(values) == 4:
                    break
            if not values:
                continue
            while len(values) < 4:
                values.append(float("nan"))
            sample_id = parsed["sample_id"]
            item = {
                "K1_contour_1": values[0],
                "K1_contour_2": values[1],
                "K1_contour_3": values[2],
                "K1_contour_4": values[3],
                "K1_target": values[0],
                "K1_source_file": str(path),
                "K1_source_line": line_number,
            }
            previous = result.get(sample_id)
            if previous and not np.allclose(
                [previous[f"K1_contour_{i}"] for i in range(1, 5)],
                values,
                equal_nan=True,
            ):
                raise ValueError(f"Conflicting K1 entries for {sample_id}")
            result[sample_id] = item
    return result


def index_raw_files(main_dataset: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    order: list[str] = []
    records: dict[str, dict[str, Any]] = {}
    groups = [
        ("raw_data_three_case", False),
        ("all_holes_raw_data_three_case", True),
    ]
    for directory_name, force_holes in groups:
        paths = glob_in_native_order(main_dataset / directory_name, "*.npy")
        for path in paths:
            parsed = parse_sample_name(path.name, force_holes=force_holes)
            sample_id = parsed["sample_id"]
            if sample_id in records:
                raise ValueError(f"Duplicate RAW sample_id: {sample_id}")
            parsed.update(
                {
                    "raw_index": len(order),
                    "raw_file": str(path),
                    "raw_source_group": directory_name,
                }
            )
            records[sample_id] = parsed
            order.append(sample_id)
    return order, records


def index_representation(
    main_dataset: Path,
    method: str,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    suffix = {
        "tucker": "_g12_tucker.npy",
        "cp": "_g12_cp.npy",
        "hdmr": "_g12.npy",
        "empr": "_g12.npy",
    }[method]
    groups = [
        (f"all_holes_{method}_three_case", True),
        (f"{method}_three_case", False),
    ]
    order: list[str] = []
    mapping: dict[str, dict[str, Any]] = {}
    for directory_name, force_holes in groups:
        paths = glob_in_native_order(main_dataset / directory_name, f"*{suffix}")
        for path in paths:
            parsed = parse_sample_name(path.name, force_holes=force_holes)
            sample_id = parsed["sample_id"]
            if sample_id in mapping:
                raise ValueError(f"Duplicate {method} sample_id: {sample_id}")
            mapping[sample_id] = {
                f"{method}_index": len(order),
                f"{method}_g12_file": str(path),
            }
            order.append(sample_id)
    return order, mapping


def index_odb_files(three_cases: Path) -> dict[str, list[str]]:
    search_roots = [
        ("edge_crack_cases", False),
        ("hole_crack_cases", False),
        ("internal_crack_cases", False),
        ("edge_crack_cases_with_holes", True),
        ("hole_crack_cases_with_holes", True),
        ("internal_crack_cases_holes", True),
    ]
    result: dict[str, list[str]] = defaultdict(list)
    for directory_name, force_holes in search_roots:
        root = three_cases / directory_name
        if not root.exists():
            continue
        for directory, _, files in os.walk(root):
            for filename in files:
                if not filename.lower().endswith(".odb"):
                    continue
                try:
                    parsed = parse_sample_name(filename, force_holes=force_holes)
                except ValueError:
                    continue
                result[parsed["sample_id"]].append(str(Path(directory) / filename))
    return dict(result)


def replace_component(path: Path, source: str, target: str) -> Path:
    return path.with_name(path.name.replace(source, target, 1))


def pad_component(array: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    return np.pad(
        array,
        (
            (0, target_shape[0] - array.shape[0]),
            (0, target_shape[1] - array.shape[1]),
        ),
        mode="constant",
    )


def verify_representation_samples(
    final_array_path: Path,
    method: str,
    order: list[str],
    mapping: dict[str, dict[str, Any]],
    sample_count: int = 24,
) -> dict[str, Any]:
    final_array = np.load(final_array_path, mmap_mode="r")
    indices = np.linspace(0, len(order) - 1, sample_count, dtype=int)
    exact = 0
    source_token = f"_g12_{method}.npy" if method in {"tucker", "cp"} else "_g12.npy"
    for index in indices:
        g12_path = Path(mapping[order[index]][f"{method}_g12_file"])
        g13_path = replace_component(g12_path, source_token, source_token.replace("g12", "g13"))
        g23_path = replace_component(g12_path, source_token, source_token.replace("g12", "g23"))
        g12 = np.load(g12_path)
        g13 = np.load(g13_path)
        g23 = np.load(g23_path)
        target_shape = (11, 10)
        expected = np.stack(
            [
                pad_component(g12, target_shape),
                pad_component(g13, target_shape),
                pad_component(g23, target_shape),
            ],
            axis=0,
        )
        exact += int(np.array_equal(final_array[index], expected))
    return {
        "checked": int(len(indices)),
        "exact_matches": exact,
        "passed": exact == len(indices),
        "final_shape": list(final_array.shape),
    }


def verify_raw_samples(
    final_array_path: Path,
    order: list[str],
    records: dict[str, dict[str, Any]],
    sample_count: int = 48,
) -> dict[str, Any]:
    final_array = np.load(final_array_path, mmap_mode="r")
    indices = np.linspace(0, len(order) - 1, sample_count, dtype=int)
    exact = 0
    for index in indices:
        source = np.load(records[order[index]]["raw_file"])
        exact += int(np.array_equal(final_array[index], source))
    return {
        "checked": int(len(indices)),
        "exact_matches": exact,
        "passed": exact == len(indices),
        "final_shape": list(final_array.shape),
    }


def verify_labels(
    labels_path: Path,
    order: list[str],
    records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    actual = np.load(labels_path)
    expected = np.array([records[sample_id]["K1_target"] for sample_id in order])
    difference = np.abs(actual - expected)
    return {
        "count": int(len(actual)),
        "passed": bool(np.array_equal(actual, expected)),
        "max_abs_difference": float(difference.max(initial=0.0)),
        "mismatch_count": int(np.count_nonzero(difference)),
    }


def create_distribution(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    geometry_counts = Counter()
    angle_counts: dict[str, set[int]] = defaultdict(set)
    load_counts: dict[str, set[int]] = defaultdict(set)
    length_counts: dict[str, set[int]] = defaultdict(set)
    family_sizes = Counter()
    for record in records.values():
        group = f"{'Holes' if record['has_holes'] else 'NoHoles'}_{record['geometry']}"
        geometry_counts[group] += 1
        angle_counts[group].add(record["angle_deg"])
        load_counts[group].add(record["load_mpa"])
        length_counts[group].add(record["crack_length_mm"])
        family_sizes[record["load_family_id"]] += 1
    return {
        "geometry_counts": dict(sorted(geometry_counts.items())),
        "angles": {key: sorted(value) for key, value in sorted(angle_counts.items())},
        "loads": {key: sorted(value) for key, value in sorted(load_counts.items())},
        "crack_lengths": {
            key: sorted(value) for key, value in sorted(length_counts.items())
        },
        "load_family_size_histogram": dict(
            sorted(Counter(family_sizes.values()).items())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    final_version = project_root / "run_simulation_and_process" / "final-version"
    main_dataset = final_version / "MAIN_DATASET"
    three_cases = main_dataset / "Three_cases"
    final_data = project_root / "FINAL-AUTO-DATA"

    raw_order, records = index_raw_files(main_dataset)
    if len(raw_order) != 122_339:
        raise ValueError(f"Expected 122339 RAW rows, found {len(raw_order)}")

    k1_values = {}
    k1_values.update(
        load_k1_file(three_cases / "All_K1_combined_results.txt", force_holes=False)
    )
    k1_values.update(
        load_k1_file(
            three_cases / "All_Holes_K1_combined_results.txt", force_holes=True
        )
    )
    missing_k1 = sorted(set(records) - set(k1_values))
    if missing_k1:
        raise ValueError(f"{len(missing_k1)} samples have no K1 entry: {missing_k1[:5]}")
    for sample_id, record in records.items():
        record.update(k1_values[sample_id])

    odb_files = index_odb_files(three_cases)
    for sample_id, record in records.items():
        paths = odb_files.get(sample_id, [])
        record["odb_available"] = bool(paths)
        record["odb_count"] = len(paths)
        record["odb_path"] = paths[0] if paths else ""
        record["coordinates_recoverable_from_odb"] = bool(paths)
        record["target_nodes"] = 110
        record["nominal_roi_radius_mm"] = 8.0
        record["nominal_mesh_seed_mm"] = 2.0

    methods = ["tucker", "cp", "hdmr", "empr"]
    method_orders: dict[str, list[str]] = {}
    method_mappings: dict[str, dict[str, dict[str, Any]]] = {}
    coverage: dict[str, Any] = {}
    for method in methods:
        order, mapping = index_representation(main_dataset, method)
        method_orders[method] = order
        method_mappings[method] = mapping
        missing = sorted(set(records) - set(mapping))
        extra = sorted(set(mapping) - set(records))
        coverage[method] = {
            "count": len(order),
            "unique_count": len(set(order)),
            "missing_from_raw": len(missing),
            "extra_vs_raw": len(extra),
            "same_sample_set": not missing and not extra,
        }
        if missing or extra:
            raise ValueError(
                f"{method}: missing={len(missing)}, extra={len(extra)}"
            )
        for sample_id, method_data in mapping.items():
            records[sample_id].update(method_data)

    raw_labels_path = final_data / "combined_ALL_RAW_sif.npy"
    method_label_paths = {
        "tucker": final_data / "Combined_Auto_ALL_3cases_tucker_sif_labels.npy",
        "cp": final_data / "Combined_ALL_CP_sif.npy",
        "hdmr": final_data / "Combined_Auto_ALL_3cases_hdmr_sif_labels.npy",
        "empr": final_data / "Combined_Auto_ALL_3cases_empr_sif_labels.npy",
    }
    method_array_paths = {
        "tucker": final_data / "Combined_Auto_ALL_3cases_tucker_g_tensor.npy",
        "cp": final_data / "Combined_ALL_CP.npy",
        "hdmr": final_data / "Combined_Auto_ALL_3cases_hdmr_g_tensor.npy",
        "empr": final_data / "Combined_Auto_ALL_3cases_empr_g_tensor.npy",
    }

    label_validation = {
        "raw": verify_labels(raw_labels_path, raw_order, records)
    }
    representation_validation: dict[str, Any] = {
        "raw": verify_raw_samples(
            final_data / "combined_ALL_RAW.npy", raw_order, records
        )
    }
    for method in methods:
        label_validation[method] = verify_labels(
            method_label_paths[method], method_orders[method], records
        )
        representation_validation[method] = verify_representation_samples(
            method_array_paths[method],
            method,
            method_orders[method],
            method_mappings[method],
        )

    ordered_records = [records[sample_id] for sample_id in raw_order]
    fieldnames = [
        "sample_id",
        "load_family_id",
        "case_id",
        "geometry",
        "has_holes",
        "angle_deg",
        "load_mpa",
        "crack_length_mm",
        "crack_tip",
        "K1_contour_1",
        "K1_contour_2",
        "K1_contour_3",
        "K1_contour_4",
        "K1_target",
        "raw_index",
        "tucker_index",
        "cp_index",
        "hdmr_index",
        "empr_index",
        "raw_source_group",
        "raw_file",
        "tucker_g12_file",
        "cp_g12_file",
        "hdmr_g12_file",
        "empr_g12_file",
        "K1_source_file",
        "K1_source_line",
        "odb_available",
        "odb_count",
        "odb_path",
        "coordinates_recoverable_from_odb",
        "target_nodes",
        "nominal_roi_radius_mm",
        "nominal_mesh_seed_mm",
    ]
    manifest_path = output_dir / "canonical_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered_records)

    duplicate_count = len(raw_order) - len(set(raw_order))
    report = {
        "project_root": str(project_root),
        "manifest_path": str(manifest_path),
        "row_count": len(raw_order),
        "unique_sample_ids": len(set(raw_order)),
        "duplicate_sample_ids": duplicate_count,
        "coverage": coverage,
        "label_validation": label_validation,
        "representation_validation": representation_validation,
        "odb_available_count": sum(
            bool(record["odb_available"]) for record in ordered_records
        ),
        "distribution": create_distribution(records),
        "ordering": {
            "raw": ["NoHoles", "Holes"],
            "tucker_cp_hdmr_empr": ["Holes", "NoHoles"],
        },
        "all_checks_passed": (
            duplicate_count == 0
            and all(item["same_sample_set"] for item in coverage.values())
            and all(item["passed"] for item in label_validation.values())
            and all(item["passed"] for item in representation_validation.values())
        ),
    }
    report_path = output_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
