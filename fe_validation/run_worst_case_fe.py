from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import run_fixed_fe_campaign as campaign


def main() -> None:
    case = {
        "case_id": "W01",
        "family": "Holes_HC",
        "level": "historical_worst",
        "angle_deg": "68",
        "load_mpa": "20",
        "crack_length_mm": "18",
        "rng_seed": "20260912",
    }
    items = [(case, tag, size) for tag, size in campaign.MESHES]
    results = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(campaign.execute, item) for item in items]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: ("coarse", "reference", "fine").index(row["mesh_level"]))
    fields = sorted({key for row in results for key in row})
    with (campaign.HERE / "worst_case_execution_status.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    failed = sum(row["status"] != "COMPLETED" for row in results)
    print(json.dumps({"attempted": 3, "completed": 3 - failed, "failed": failed}, indent=2))


if __name__ == "__main__":
    main()
