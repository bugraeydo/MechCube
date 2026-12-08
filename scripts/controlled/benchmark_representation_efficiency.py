"""Stage-level runtime, memory and storage audit for primary Ridge pipelines."""

from __future__ import annotations

import gc
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np

from run_four_method_compact_ridge import (
    coefficient_order,
    component_features,
    fit_component_statistics,
    fit_pair_bases,
)
from run_raw660_ridge import raw_features
from run_shared_tucker_core_pareto import (
    CanonicalRaw,
    MANIFEST_PATH,
    benchmark_split,
    ROOT,
    choose_ranks,
    eigensystem,
    fit_channel_statistics,
    fit_flat_covariance_and_mean,
    fit_mode_covariances,
    fit_ridge,
    pca_features,
    read_manifest,
    tucker_features,
)


SPLIT_PATH = benchmark_split("grouped_load_family_seed42.npz")
OUTPUT = ROOT / "results" / "representation_efficiency_benchmark.json"


def rss_mb() -> float:
    """Return the current Windows working set without an external dependency."""
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    process = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    )
    if not ok:
        return float("nan")
    return counters.WorkingSetSize / 1024**2


def timed(function):
    before_memory = rss_mb()
    started = time.perf_counter()
    result = function()
    return result, {
        "seconds": float(time.perf_counter() - started),
        "rss_before_mb": before_memory,
        "rss_after_mb": rss_mb(),
        "rss_change_mb": rss_mb() - before_memory,
    }


def release(*values) -> None:
    for value in values:
        del value
    gc.collect()


def main() -> None:
    manifest = read_manifest(MANIFEST_PATH)
    split = np.load(SPLIT_PATH)
    subsets = {
        "train": split["train_raw_idx"].astype(np.int64),
        "validation": split["val_raw_idx"].astype(np.int64),
        "test": split["test_raw_idx"].astype(np.int64),
    }
    targets = {
        name: manifest["K1_target"][indices] / manifest["load_mpa"][indices]
        for name, indices in subsets.items()
    }
    test_load = manifest["load_mpa"][subsets["test"]]
    source = CanonicalRaw(manifest)
    report = {
        "experiment": "stage-level representation efficiency benchmark",
        "split": SPLIT_PATH.name,
        "sample_counts": {
            name: int(len(indices)) for name, indices in subsets.items()
        },
        "dtype_for_model_inputs": "float32",
        "methods": {},
    }

    # Raw-660
    raw_report = {"stages": {}}
    (raw_stats, raw_report["stages"]["scaling_statistics"]) = timed(
        lambda: fit_channel_statistics(source, subsets["train"])
    )
    mean, scale = raw_stats
    (raw_sets, raw_report["stages"]["feature_materialization"]) = timed(
        lambda: {
            name: raw_features(source, indices, mean, scale)
            for name, indices in subsets.items()
        }
    )
    (raw_outcome, raw_report["stages"]["ridge_fit_and_test_inference"]) = timed(
        lambda: fit_ridge(
            raw_sets["train"],
            raw_sets["validation"],
            raw_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
    )
    raw_report.update(
        {
            "input_coefficients_per_sample": 660,
            "input_bytes_per_sample_float32": 660 * 4,
            "shared_representation_metadata_values": 12,
            "shared_representation_metadata_description": (
                "six channel means and six channel scales"
            ),
            "test_K1_metrics": raw_outcome["test_K1_metrics"],
        }
    )
    report["methods"]["Raw-660"] = raw_report
    del raw_sets, raw_outcome
    gc.collect()

    # Tucker-240
    tucker_report = {"stages": {}}
    (tucker_stats, tucker_report["stages"]["scaling_statistics"]) = timed(
        lambda: fit_channel_statistics(source, subsets["train"])
    )
    mean, scale = tucker_stats
    (basis_result, tucker_report["stages"]["basis_fit"]) = timed(
        lambda: [
            eigensystem(covariance)
            for covariance in fit_mode_covariances(
                source, subsets["train"], mean, scale
            )
        ]
    )
    mode_values = [item[0] for item in basis_result]
    bases = [item[1] for item in basis_result]
    ranks = choose_ranks(mode_values, 240)
    (tucker_sets, tucker_report["stages"]["projection"]) = timed(
        lambda: {
            name: tucker_features(
                source, indices, mean, scale, bases, ranks
            )
            for name, indices in subsets.items()
        }
    )
    (
        tucker_outcome,
        tucker_report["stages"]["ridge_fit_and_test_inference"],
    ) = timed(
        lambda: fit_ridge(
            tucker_sets["train"],
            tucker_sets["validation"],
            tucker_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
    )
    tucker_basis_values = int(
        sum(size * rank for size, rank in zip((11, 10, 6), ranks))
    )
    tucker_report.update(
        {
            "ranks": list(ranks),
            "input_coefficients_per_sample": int(np.prod(ranks)),
            "input_bytes_per_sample_float32": int(np.prod(ranks)) * 4,
            "shared_representation_metadata_values": tucker_basis_values + 12,
            "shared_representation_metadata_breakdown": {
                "retained_mode_basis_values": tucker_basis_values,
                "channel_mean_scale_values": 12,
            },
            "test_K1_metrics": tucker_outcome["test_K1_metrics"],
        }
    )
    report["methods"]["Tucker-240"] = tucker_report
    del tucker_sets, tucker_outcome, basis_result, mode_values, bases
    gc.collect()

    # HDMR-240
    hdmr_report = {"stages": {}}
    (
        hdmr_stats,
        hdmr_report["stages"]["component_scaling_statistics"],
    ) = timed(
        lambda: fit_component_statistics(source, subsets["train"], "HDMR")
    )
    means, scales = hdmr_stats
    (pair_result, hdmr_report["stages"]["pair_basis_fit"]) = timed(
        lambda: fit_pair_bases(
            source, subsets["train"], "HDMR", means, scales
        )
    )
    pair_values, pair_bases = pair_result
    order = coefficient_order(pair_values, 240 - 28)
    (hdmr_sets, hdmr_report["stages"]["component_projection"]) = timed(
        lambda: {
            name: component_features(
                source,
                indices,
                "HDMR",
                means,
                scales,
                pair_bases,
                order,
            )
            for name, indices in subsets.items()
        }
    )
    (
        hdmr_outcome,
        hdmr_report["stages"]["ridge_fit_and_test_inference"],
    ) = timed(
        lambda: fit_ridge(
            hdmr_sets["train"],
            hdmr_sets["validation"],
            hdmr_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
    )
    allocation = {
        pair: int(sum(name == pair for name, _, _ in order))
        for pair in ("g12", "g13", "g23")
    }
    pair_dimensions = {"g12": 110, "g13": 66, "g23": 60}
    retained_pair_basis_values = int(
        sum(pair_dimensions[name] * count for name, count in allocation.items())
    )
    statistics_values = int(
        sum(np.size(value) for value in means.values())
        + sum(np.size(value) for value in scales.values())
    )
    hdmr_report.update(
        {
            "pair_coefficient_allocation": allocation,
            "input_coefficients_per_sample": 240,
            "input_bytes_per_sample_float32": 240 * 4,
            "shared_representation_metadata_values": (
                retained_pair_basis_values + statistics_values
            ),
            "shared_representation_metadata_breakdown": {
                "retained_pair_basis_values": retained_pair_basis_values,
                "component_mean_scale_values": statistics_values,
            },
            "test_K1_metrics": hdmr_outcome["test_K1_metrics"],
        }
    )
    report["methods"]["HDMR-240"] = hdmr_report
    del hdmr_sets, hdmr_outcome, pair_result, pair_values, pair_bases
    gc.collect()

    # PCA-240
    pca_report = {"stages": {}}
    (pca_stats, pca_report["stages"]["scaling_statistics"]) = timed(
        lambda: fit_channel_statistics(source, subsets["train"])
    )
    mean, scale = pca_stats
    (flat_result, pca_report["stages"]["basis_fit"]) = timed(
        lambda: fit_flat_covariance_and_mean(
            source, subsets["train"], mean, scale
        )
    )
    flat_covariance, flat_mean = flat_result
    pca_values, pca_vectors = eigensystem(flat_covariance)
    pca_basis = pca_vectors[:, :240]
    (pca_sets, pca_report["stages"]["projection"]) = timed(
        lambda: {
            name: pca_features(
                source,
                indices,
                mean,
                scale,
                flat_mean,
                pca_basis,
            )
            for name, indices in subsets.items()
        }
    )
    (pca_outcome, pca_report["stages"]["ridge_fit_and_test_inference"]) = timed(
        lambda: fit_ridge(
            pca_sets["train"],
            pca_sets["validation"],
            pca_sets["test"],
            targets["train"],
            targets["validation"],
            targets["test"],
            test_load,
        )
    )
    pca_report.update(
        {
            "input_coefficients_per_sample": 240,
            "input_bytes_per_sample_float32": 240 * 4,
            "shared_representation_metadata_values": 660 * 240 + 660 + 12,
            "shared_representation_metadata_breakdown": {
                "retained_pca_basis_values": 660 * 240,
                "flat_mean_values": 660,
                "channel_mean_scale_values": 12,
            },
            "retained_variance_fraction": float(
                pca_values[:240].sum() / pca_values.sum()
            ),
            "test_K1_metrics": pca_outcome["test_K1_metrics"],
        }
    )
    report["methods"]["PCA-240"] = pca_report

    sample_count = len(manifest["sample_id"])
    for method in report["methods"].values():
        method["amortized_representation_values_per_sample"] = float(
            method["input_coefficients_per_sample"]
            + method["shared_representation_metadata_values"] / sample_count
        )
        method["total_stage_seconds"] = float(
            sum(stage["seconds"] for stage in method["stages"].values())
        )
    report["notes"] = [
        "RSS values are process working-set snapshots at stage boundaries, not sampled peak allocations.",
        "Timings include feature materialization for train, validation and test.",
        "Ridge stage includes train-only feature standardization, alpha selection, final fit and test inference.",
    ]
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)
    for name, item in report["methods"].items():
        print(
            f"{name}: total={item['total_stage_seconds']:.3f}s "
            f"input={item['input_bytes_per_sample_float32']}B "
            f"shared={item['shared_representation_metadata_values']} values",
            flush=True,
        )


if __name__ == "__main__":
    main()
