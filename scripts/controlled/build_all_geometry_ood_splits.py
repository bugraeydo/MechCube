"""Create validated leave-one-geometry-stratum-out splits for all six strata."""

from __future__ import annotations

import json
from pathlib import Path

from build_splits import (
    build_ood_geometry_split,
    family_overlap,
    read_manifest,
    save_assignment_csv,
    save_split_npz,
    summarize_split,
    validate_npz,
)


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests" / "canonical_manifest.csv"
OUTPUT_DIR = ROOT / "splits" / "geometry_logo"
STRATA = (
    "NoHoles_EC",
    "NoHoles_HC",
    "NoHoles_IC",
    "Holes_EC",
    "Holes_HC",
    "Holes_IC",
)


def main() -> None:
    records = read_manifest(MANIFEST)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"seed": 42, "strata": {}}
    for stratum in STRATA:
        assignment, metadata = build_ood_geometry_split(
            records,
            seed=42,
            train_ratio=0.70,
            val_ratio=0.15,
            test_stratum=stratum,
        )
        stem = f"ood_geometry_{stratum.lower()}_seed42"
        npz_path = OUTPUT_DIR / f"{stem}.npz"
        csv_path = OUTPUT_DIR / f"{stem}_assignments.csv"
        save_split_npz(npz_path, records, assignment)
        save_assignment_csv(csv_path, records, assignment)
        summary = summarize_split(stem, records, assignment, metadata)
        summary["family_overlap"] = family_overlap(records, assignment)
        summary["npz_validation"] = validate_npz(npz_path, records, assignment)
        report["strata"][stratum] = summary
        counts = {
            subset: sum(value == subset for value in assignment.values())
            for subset in ("train", "val", "test")
        }
        print(
            f"{stratum}: "
            + ", ".join(
                f"{subset}={counts[subset]:,}"
                for subset in ("train", "val", "test")
            ),
            flush=True,
        )
    (OUTPUT_DIR / "geometry_logo_validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
