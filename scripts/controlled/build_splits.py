from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SUBSETS = ("train", "val", "test")
INDEX_COLUMNS = ("raw_index", "tucker_index", "cp_index", "hdmr_index", "empr_index")


def read_manifest(path: Path) -> list[dict[str, Any]]:
    integer_fields = {
        "angle_deg",
        "load_mpa",
        "crack_length_mm",
        "raw_index",
        "tucker_index",
        "cp_index",
        "hdmr_index",
        "empr_index",
    }
    float_fields = {"K1_target"}
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for field in integer_fields:
                row[field] = int(row[field])
            for field in float_fields:
                row[field] = float(row[field])
            row["has_holes"] = row["has_holes"].lower() == "true"
            row["stratum"] = (
                f"{'Holes' if row['has_holes'] else 'NoHoles'}_{row['geometry']}"
            )
            records.append(row)
    return records


def stable_rng(seed: int, token: str) -> np.random.Generator:
    token_seed = zlib.crc32(token.encode("utf-8"))
    return np.random.default_rng(np.uint64(seed) + np.uint64(token_seed))


def split_sizes(count: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    train = int(np.floor(count * ratios[0]))
    val = int(np.floor(count * ratios[1]))
    test = count - train - val
    return train, val, test


def build_iid_split(
    records: list[dict[str, Any]],
    seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, str]:
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_stratum[record["stratum"]].append(record["sample_id"])

    assignment: dict[str, str] = {}
    for stratum, sample_ids in sorted(by_stratum.items()):
        shuffled = np.array(sample_ids, dtype=object)
        stable_rng(seed, f"iid:{stratum}").shuffle(shuffled)
        n_train, n_val, _ = split_sizes(len(shuffled), ratios)
        for sample_id in shuffled[:n_train]:
            assignment[str(sample_id)] = "train"
        for sample_id in shuffled[n_train : n_train + n_val]:
            assignment[str(sample_id)] = "val"
        for sample_id in shuffled[n_train + n_val :]:
            assignment[str(sample_id)] = "test"
    return assignment


def grouped_greedy_assignment(
    groups: list[tuple[str, int]],
    target_rows: dict[str, float],
    rng: np.random.Generator,
) -> dict[str, str]:
    shuffled = list(groups)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda item: item[1], reverse=True)
    current = {subset: 0 for subset in SUBSETS}
    assignment: dict[str, str] = {}
    for group_id, size in shuffled:
        deficits = {
            subset: target_rows[subset] - current[subset] for subset in SUBSETS
        }
        subset = max(SUBSETS, key=lambda name: (deficits[name], -current[name]))
        assignment[group_id] = subset
        current[subset] += size
    return assignment


def build_grouped_split(
    records: list[dict[str, Any]],
    seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, str]:
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        families[record["load_family_id"]].append(record)

    families_by_stratum: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for family_id, family_records in families.items():
        strata = {record["stratum"] for record in family_records}
        if len(strata) != 1:
            raise ValueError(f"Family crosses strata: {family_id}")
        stratum = next(iter(strata))
        families_by_stratum[stratum].append((family_id, len(family_records)))

    family_assignment: dict[str, str] = {}
    for stratum, groups in sorted(families_by_stratum.items()):
        total_rows = sum(size for _, size in groups)
        target_rows = {
            subset: total_rows * ratio for subset, ratio in zip(SUBSETS, ratios)
        }
        family_assignment.update(
            grouped_greedy_assignment(
                groups,
                target_rows,
                stable_rng(seed, f"grouped:{stratum}"),
            )
        )
    return {
        record["sample_id"]: family_assignment[record["load_family_id"]]
        for record in records
    }


def build_ood_angle_split(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float],
) -> tuple[dict[str, str], dict[str, dict[str, list[int]]]]:
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_stratum[record["stratum"]].append(record)

    assignment: dict[str, str] = {}
    angle_blocks: dict[str, dict[str, list[int]]] = {}
    for stratum, stratum_records in sorted(by_stratum.items()):
        angles = sorted({record["angle_deg"] for record in stratum_records})
        n_train, n_val, _ = split_sizes(len(angles), ratios)
        if min(n_train, n_val, len(angles) - n_train - n_val) < 1:
            raise ValueError(f"Not enough unique angles for OOD split: {stratum}")
        blocks = {
            "train": angles[:n_train],
            "val": angles[n_train : n_train + n_val],
            "test": angles[n_train + n_val :],
        }
        angle_blocks[stratum] = blocks
        reverse = {
            angle: subset for subset, values in blocks.items() for angle in values
        }
        for record in stratum_records:
            assignment[record["sample_id"]] = reverse[record["angle_deg"]]
    return assignment, angle_blocks


def build_ood_geometry_split(
    records: list[dict[str, Any]],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_stratum: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    available_strata = sorted({record["stratum"] for record in records})
    if test_stratum not in available_strata:
        raise ValueError(
            f"Unknown OOD test stratum {test_stratum!r}; "
            f"available strata are {available_strata}"
        )

    remaining_ratio = train_ratio + val_ratio
    normalized_targets = {
        "train": train_ratio / remaining_ratio,
        "val": val_ratio / remaining_ratio,
    }
    assignment: dict[str, str] = {}
    families_by_stratum: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for record in records:
        if record["stratum"] == test_stratum:
            assignment[record["sample_id"]] = "test"
        else:
            families_by_stratum[record["stratum"]][record["load_family_id"]].append(
                record
            )

    for stratum, families in sorted(families_by_stratum.items()):
        groups = [(family_id, len(rows)) for family_id, rows in families.items()]
        shuffled = list(groups)
        stable_rng(seed, f"ood-geometry:{test_stratum}:{stratum}").shuffle(shuffled)
        shuffled.sort(key=lambda item: item[1], reverse=True)
        total_rows = sum(size for _, size in shuffled)
        target_rows = {
            subset: total_rows * ratio
            for subset, ratio in normalized_targets.items()
        }
        current = {"train": 0, "val": 0}
        family_assignment: dict[str, str] = {}
        for family_id, size in shuffled:
            deficits = {
                subset: target_rows[subset] - current[subset]
                for subset in ("train", "val")
            }
            subset = max(
                ("train", "val"),
                key=lambda name: (deficits[name], -current[name]),
            )
            family_assignment[family_id] = subset
            current[subset] += size

        for family_id, family_records in families.items():
            subset = family_assignment[family_id]
            for record in family_records:
                assignment[record["sample_id"]] = subset

    metadata = {
        "kind": "leave-one-geometry-stratum-out",
        "test_stratum": test_stratum,
        "train_validation_group": "load_family_id",
        "remaining_train_val_ratios": normalized_targets,
    }
    return assignment, metadata


def family_overlap(
    records: list[dict[str, Any]],
    assignment: dict[str, str],
) -> dict[str, Any]:
    subsets_by_family: dict[str, set[str]] = defaultdict(set)
    for record in records:
        subsets_by_family[record["load_family_id"]].add(
            assignment[record["sample_id"]]
        )
    leaking = {
        family: sorted(subsets)
        for family, subsets in subsets_by_family.items()
        if len(subsets) > 1
    }
    return {
        "family_count": len(subsets_by_family),
        "families_crossing_subsets": len(leaking),
        "sample_leaking_families": dict(list(sorted(leaking.items()))[:20]),
    }


def assignment_hash(assignment: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for sample_id, subset in sorted(assignment.items()):
        digest.update(f"{sample_id},{subset}\n".encode("utf-8"))
    return digest.hexdigest()


def summarize_split(
    name: str,
    records: list[dict[str, Any]],
    assignment: dict[str, str],
    angle_blocks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if set(assignment) != {record["sample_id"] for record in records}:
        raise ValueError(f"{name}: assignment does not cover the complete manifest")

    subset_ids = {
        subset: {
            record["sample_id"]
            for record in records
            if assignment[record["sample_id"]] == subset
        }
        for subset in SUBSETS
    }
    if any(
        subset_ids[left] & subset_ids[right]
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError(f"{name}: overlapping subsets")

    summary: dict[str, Any] = {
        "name": name,
        "assignment_sha256": assignment_hash(assignment),
        "counts": {},
        "family_leakage": family_overlap(records, assignment),
        "angle_blocks": angle_blocks,
    }
    for subset in SUBSETS:
        selected = [
            record
            for record in records
            if assignment[record["sample_id"]] == subset
        ]
        k1 = np.array([record["K1_target"] for record in selected], dtype=float)
        normalized = np.array(
            [record["K1_target"] / record["load_mpa"] for record in selected],
            dtype=float,
        )
        summary["counts"][subset] = {
            "rows": len(selected),
            "fraction": len(selected) / len(records),
            "strata": dict(sorted(Counter(r["stratum"] for r in selected).items())),
            "unique_load_families": len({r["load_family_id"] for r in selected}),
            "K1_min": float(k1.min()),
            "K1_max": float(k1.max()),
            "K1_mean": float(k1.mean()),
            "K1_over_load_min": float(normalized.min()),
            "K1_over_load_max": float(normalized.max()),
            "K1_over_load_mean": float(normalized.mean()),
        }
    return summary


def save_split_npz(
    path: Path,
    records: list[dict[str, Any]],
    assignment: dict[str, str],
) -> None:
    arrays: dict[str, np.ndarray] = {}
    for subset in SUBSETS:
        selected = [
            record
            for record in records
            if assignment[record["sample_id"]] == subset
        ]
        arrays[f"{subset}_sample_id"] = np.array(
            [record["sample_id"] for record in selected], dtype=str
        )
        for column in INDEX_COLUMNS:
            method = column.removesuffix("_index")
            arrays[f"{subset}_{method}_idx"] = np.array(
                [record[column] for record in selected], dtype=np.int64
            )
    np.savez_compressed(path, **arrays)


def save_assignment_csv(
    path: Path,
    records: list[dict[str, Any]],
    assignment: dict[str, str],
) -> None:
    columns = [
        "sample_id",
        "subset",
        "stratum",
        "load_family_id",
        "angle_deg",
        "load_mpa",
        "crack_length_mm",
        *INDEX_COLUMNS,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "sample_id": record["sample_id"],
                    "subset": assignment[record["sample_id"]],
                    "stratum": record["stratum"],
                    "load_family_id": record["load_family_id"],
                    "angle_deg": record["angle_deg"],
                    "load_mpa": record["load_mpa"],
                    "crack_length_mm": record["crack_length_mm"],
                    **{column: record[column] for column in INDEX_COLUMNS},
                }
            )


def validate_npz(
    path: Path,
    records: list[dict[str, Any]],
    assignment: dict[str, str],
) -> dict[str, Any]:
    data = np.load(path)
    checks: dict[str, Any] = {}
    for subset in SUBSETS:
        expected = [
            record
            for record in records
            if assignment[record["sample_id"]] == subset
        ]
        sample_ids = data[f"{subset}_sample_id"]
        checks[subset] = {
            "row_count": len(sample_ids),
            "sample_ids_exact": bool(
                np.array_equal(
                    sample_ids,
                    np.array([r["sample_id"] for r in expected], dtype=str),
                )
            ),
            "index_ranges_valid": {},
        }
        for column in INDEX_COLUMNS:
            method = column.removesuffix("_index")
            indices = data[f"{subset}_{method}_idx"]
            checks[subset]["index_ranges_valid"][method] = bool(
                len(indices) == len(expected)
                and indices.min(initial=0) >= 0
                and indices.max(initial=0) < len(records)
                and len(np.unique(indices)) == len(indices)
            )
    checks["passed"] = all(
        item["sample_ids_exact"]
        and all(item["index_ranges_valid"].values())
        for subset, item in checks.items()
        if subset in SUBSETS
    )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    ratios = (args.train_ratio, args.val_ratio, test_ratio)
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError(f"Invalid split ratios: {ratios}")

    records = read_manifest(args.manifest.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    iid = build_iid_split(records, args.seed, ratios)
    grouped = build_grouped_split(records, args.seed, ratios)
    ood_angle, angle_blocks = build_ood_angle_split(records, ratios)
    ood_geometry, geometry_metadata = build_ood_geometry_split(
        records,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_stratum="Holes_HC",
    )
    splits = {
        "iid_stratified_seed42": (iid, None),
        "grouped_load_family_seed42": (grouped, None),
        "ood_angle_extrapolation": (ood_angle, angle_blocks),
        "ood_geometry_holes_hc_seed42": (ood_geometry, geometry_metadata),
    }

    report: dict[str, Any] = {
        "manifest": str(args.manifest.resolve()),
        "manifest_rows": len(records),
        "seed": args.seed,
        "ratios": dict(zip(SUBSETS, ratios)),
        "splits": {},
    }
    for name, (assignment, blocks) in splits.items():
        npz_path = output_dir / f"{name}.npz"
        csv_path = output_dir / f"{name}_assignments.csv"
        save_split_npz(npz_path, records, assignment)
        save_assignment_csv(csv_path, records, assignment)
        summary = summarize_split(name, records, assignment, blocks)
        summary["npz_path"] = str(npz_path)
        summary["assignment_csv_path"] = str(csv_path)
        summary["npz_validation"] = validate_npz(npz_path, records, assignment)
        report["splits"][name] = summary

    report["all_checks_passed"] = all(
        split["npz_validation"]["passed"]
        and sum(item["rows"] for item in split["counts"].values()) == len(records)
        for split in report["splits"].values()
    )
    report_path = output_dir / "split_validation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
