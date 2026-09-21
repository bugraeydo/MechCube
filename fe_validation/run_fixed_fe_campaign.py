from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CASE_FILE = HERE / "configs" / "campaign_cases.csv"
OUTPUT = HERE / "work" / "campaign_18x3"
BUILDER = HERE / "abaqus" / "build_corrected_parametric_case.py"
EXTRACTOR = HERE / "extraction" / "extract_odb_histories.py"
ABAQUS = os.environ.get("MECHCUBE_ABAQUS_COMMAND", "abaqus")
MESHES = (("coarse", 3.00), ("reference", 2.00), ("fine", 1.34))


def command_text(arguments: list[str]) -> str:
    return subprocess.list2cmdline([str(value) for value in arguments])


def run_logged(arguments: list[str], cwd: Path, log_path: Path, timeout: int) -> tuple[int, float]:
    start = time.perf_counter()
    result = subprocess.run(
        command_text(arguments),
        cwd=cwd,
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - start
    log_path.write_text(result.stdout or "", encoding="utf-8", errors="replace")
    return result.returncode, elapsed


def job_name(case: dict[str, str], mesh_tag: str) -> str:
    return "fe_{}_a{}_l{}_c{}_{}".format(
        case["family"].lower(),
        int(float(case["angle_deg"])),
        int(float(case["load_mpa"])),
        int(float(case["crack_length_mm"])),
        mesh_tag,
    )


def execute(item: tuple[dict[str, str], str, float]) -> dict[str, object]:
    case, mesh_tag, mesh_size = item
    name = job_name(case, mesh_tag)
    build_json = OUTPUT / f"{name}_build.json"
    inp = OUTPUT / f"{name}.inp"
    odb = OUTPUT / f"{name}.odb"
    audit = OUTPUT / f"{name}_audit.json"
    record: dict[str, object] = {
        "case_id": case["case_id"],
        "family": case["family"],
        "case_level": case["level"],
        "angle_deg": int(float(case["angle_deg"])),
        "load_mpa": int(float(case["load_mpa"])),
        "crack_length_mm": int(float(case["crack_length_mm"])),
        "mesh_level": mesh_tag,
        "nominal_seed_mm": mesh_size,
        "job_name": name,
        "status": "STARTED",
        "build_runtime_s": 0.0,
        "solve_runtime_s": 0.0,
        "extract_runtime_s": 0.0,
        "notes": "",
    }
    print(f"START {case['case_id']} {mesh_tag} {name}", flush=True)
    try:
        if not build_json.exists() or not inp.exists():
            code, elapsed = run_logged(
                [
                    ABAQUS, "cae", f"noGUI={BUILDER}", "--",
                    case["family"], case["angle_deg"], case["load_mpa"],
                    case["crack_length_mm"], mesh_tag, str(mesh_size),
                    case["rng_seed"], str(OUTPUT),
                ],
                PROJECT,
                OUTPUT / f"{name}_build.log",
                900,
            )
            record["build_runtime_s"] = elapsed
            if code != 0 or not build_json.exists() or not inp.exists():
                record["status"] = "BUILD_FAILED"
                record["notes"] = f"return_code={code}"
                return record
        if not odb.exists():
            code, elapsed = run_logged(
                [ABAQUS, f"job={name}", f"input={inp.name}", "cpus=1", "interactive"],
                OUTPUT,
                OUTPUT / f"{name}_solve.log",
                1200,
            )
            record["solve_runtime_s"] = elapsed
            if code != 0 or not odb.exists():
                record["status"] = "SOLVE_FAILED"
                record["notes"] = f"return_code={code}"
                return record
        if not audit.exists():
            code, elapsed = run_logged(
                [ABAQUS, "python", str(EXTRACTOR), str(odb), str(audit)],
                OUTPUT,
                OUTPUT / f"{name}_extract.log",
                300,
            )
            record["extract_runtime_s"] = elapsed
            if code != 0 or not audit.exists():
                record["status"] = "EXTRACT_FAILED"
                record["notes"] = f"return_code={code}"
                return record
        with build_json.open(encoding="utf-8") as stream:
            build = json.load(stream)
        with audit.open(encoding="utf-8") as stream:
            extracted = json.load(stream)
        instance = next(iter(extracted["instances"].values()))
        record.update(
            {
                "status": "COMPLETED",
                "element_count": instance["element_count"],
                "node_count": instance["node_count"],
                "element_types": json.dumps(instance["element_types"], sort_keys=True),
                "minimum_relevant_tip_dimension_mm": build.get(
                    "minimum_relevant_tip_dimension_mm"
                ),
            }
        )
        return record
    except subprocess.TimeoutExpired as error:
        record["status"] = "TIMEOUT"
        record["notes"] = str(error)
        return record
    except Exception as error:
        record["status"] = "EXCEPTION"
        record["notes"] = repr(error)
        return record
    finally:
        print(f"END {case['case_id']} {mesh_tag} {record['status']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with CASE_FILE.open(newline="", encoding="utf-8") as stream:
        cases = list(csv.DictReader(stream))
    items = [(case, tag, size) for case in cases for tag, size in MESHES]
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(execute, item) for item in items]
        for future in as_completed(futures):
            record = future.result()
            results.append(record)
            done = len(results)
            complete = sum(row["status"] == "COMPLETED" for row in results)
            failed = done - complete
            print(f"PROGRESS {done}/54 complete={complete} failed={failed}", flush=True)
    results.sort(key=lambda row: (row["case_id"], ("coarse", "reference", "fine").index(row["mesh_level"])))
    fields = sorted({key for row in results for key in row})
    with (HERE / "campaign_execution_status.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps({
        "attempted": len(results),
        "completed": sum(row["status"] == "COMPLETED" for row in results),
        "failed": sum(row["status"] != "COMPLETED" for row in results),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
