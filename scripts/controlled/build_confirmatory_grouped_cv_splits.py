"""Build five deterministic, geometry-stratified load-family outer folds."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from run_shared_tucker_core_pareto import MANIFEST_PATH, ROOT, read_manifest


OUTPUT_DIR = ROOT / "splits" / "confirmatory_grouped_cv"
SEED = 20260730
FOLD_COUNT = 5


def stratum(manifest: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(
        [
            ("Holes_" if holes else "NoHoles_") + geometry
            for holes, geometry in zip(
                manifest["has_holes"], manifest["geometry"]
            )
        ]
    )


def main() -> None:
    manifest = read_manifest(MANIFEST_PATH)
    families = manifest["load_family_id"].astype(str)
    strata = stratum(manifest)
    unique_families = np.unique(families)
    family_stratum = {
        family: str(np.unique(strata[families == family]).item())
        for family in unique_families
    }
    family_size = {
        family: int(np.sum(families == family)) for family in unique_families
    }
    rng = np.random.default_rng(SEED)
    outer_assignment: dict[str, int] = {}
    for value in sorted(set(family_stratum.values())):
        selected = [
            family
            for family in unique_families
            if family_stratum[family] == value
        ]
        rng.shuffle(selected)
        selected.sort(key=lambda family: family_size[family], reverse=True)
        fold_load = np.zeros(FOLD_COUNT, dtype=np.int64)
        for family in selected:
            fold = int(np.argmin(fold_load))
            outer_assignment[family] = fold
            fold_load[fold] += family_size[family]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"seed": SEED, "folds": {}}
    for outer_fold in range(FOLD_COUNT):
        test_families = {
            family
            for family, fold in outer_assignment.items()
            if fold == outer_fold
        }
        development = [
            family for family in unique_families if family not in test_families
        ]
        validation_families: set[str] = set()
        inner_rng = np.random.default_rng(SEED + 1000 + outer_fold)
        for value in sorted(set(family_stratum.values())):
            selected = [
                family
                for family in development
                if family_stratum[family] == value
            ]
            inner_rng.shuffle(selected)
            target = max(1, int(round(0.20 * len(selected))))
            validation_families.update(selected[:target])
        train_families = set(development) - validation_families
        subset = np.full(len(families), "", dtype="<U5")
        subset[np.isin(families, list(train_families))] = "train"
        subset[np.isin(families, list(validation_families))] = "val"
        subset[np.isin(families, list(test_families))] = "test"
        if np.any(subset == ""):
            raise RuntimeError(f"fold {outer_fold}: unassigned sample")
        arrays = {}
        for name in ("train", "val", "test"):
            indices = np.flatnonzero(subset == name).astype(np.int64)
            arrays[f"{name}_raw_idx"] = indices
            arrays[f"{name}_sample_id"] = manifest["sample_id"][indices]
        np.savez_compressed(
            OUTPUT_DIR / f"confirmatory_grouped_fold{outer_fold}.npz",
            **arrays,
        )
        report["folds"][str(outer_fold)] = {
            "train_samples": int(np.sum(subset == "train")),
            "validation_samples": int(np.sum(subset == "val")),
            "test_samples": int(np.sum(subset == "test")),
            "train_families": len(train_families),
            "validation_families": len(validation_families),
            "test_families": len(test_families),
        }
        print(f"fold={outer_fold} {report['folds'][str(outer_fold)]}")

    with (OUTPUT_DIR / "family_outer_fold_assignment.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["load_family_id", "stratum", "outer_fold"])
        for family in sorted(unique_families):
            writer.writerow(
                [family, family_stratum[family], outer_assignment[family]]
            )
    (OUTPUT_DIR / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
