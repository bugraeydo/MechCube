from __future__ import print_function

import json
import os
import re
import sys

from odbAccess import openOdb


def scalar_last(history_output):
    data = history_output.data
    return float(data[-1][1]) if data else None


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: abaqus python inspect_outlier_odb.py INPUT.odb OUTPUT.json")
    odb_path = os.path.abspath(sys.argv[1])
    output_path = os.path.abspath(sys.argv[2])
    odb = openOdb(odb_path, readOnly=True)
    try:
        assembly = odb.rootAssembly
        instances = {}
        for name, instance in assembly.instances.items():
            type_counts = {}
            for element in instance.elements:
                type_counts[element.type] = type_counts.get(element.type, 0) + 1
            instances[name] = {
                "node_count": len(instance.nodes),
                "element_count": len(instance.elements),
                "element_types": type_counts,
                "node_sets": sorted(instance.nodeSets.keys()),
                "element_sets": sorted(instance.elementSets.keys()),
            }

        steps = {}
        contour_values = {}
        k_factor_values = {}
        for step_name, step in odb.steps.items():
            regions = {}
            for region_name, region in step.historyRegions.items():
                outputs = {}
                for output_name, output in region.historyOutputs.items():
                    final_value = scalar_last(output)
                    outputs[output_name] = final_value
                    upper = output_name.upper()
                    if (
                        "K1" in upper
                        or re.search(r"\bK\s*1\b", upper)
                        or "K-FACTOR" in upper
                    ):
                        contour_values[region_name + " :: " + output_name] = final_value
                    if re.search(r"\bK\s*[12]\b", upper):
                        k_factor_values[region_name + " :: " + output_name] = final_value
                regions[region_name] = outputs
            steps[step_name] = {
                "frame_count": len(step.frames),
                "history_regions": regions,
            }

        payload = {
            "odb_path": odb_path,
            "job_data": {
                "analysis_code": str(odb.jobData.analysisCode),
                "precision": str(odb.jobData.precision),
                "version": str(odb.jobData.version),
            },
            "instances": instances,
            "steps": steps,
            "K1_like_final_history_values": contour_values,
            "K_factor_final_history_values": k_factor_values,
        }
    finally:
        odb.close()
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(output_path)
    print(json.dumps(payload["instances"], indent=2, sort_keys=True))
    print(json.dumps(payload["K1_like_final_history_values"], indent=2, sort_keys=True))
    print(json.dumps(payload["K_factor_final_history_values"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
