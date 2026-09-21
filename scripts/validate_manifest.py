from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REQUIRED = {
    "sample_id", "load_family_id", "geometry", "has_holes", "angle_deg",
    "load_mpa", "crack_length_mm", "crack_tip", "K1_target", "raw_index",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-rows", type=int, default=122339)
    args = parser.parse_args()
    count = 0
    identifiers = set()
    families = set()
    with args.manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        for row in reader:
            count += 1
            identifiers.add(row["sample_id"])
            families.add(row["load_family_id"])
    report = {
        "rows": count,
        "unique_sample_ids": len(identifiers),
        "load_families": len(families),
        "passed": count == args.expected_rows == len(identifiers),
    }
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

