"""Build reviewer-facing report and figures for the final added experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "reviewer_additional"
REPORT = ROOT / "ADDITIONAL_REVIEWER_EXPERIMENTS_REPORT.md"
COLORS = {
    "Raw-660": "#333333",
    "Tucker-120": "#2b8cbe",
    "Tucker-240": "#08589e",
    "HDMR-240": "#d95f0e",
    "PCA-240": "#999999",
    "EMPR-240": "#6a51a3",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def low_data_figure(low: dict) -> None:
    fractions = ["0.05", "0.10", "0.25", "0.50", "1.00"]
    x = np.asarray([5, 10, 25, 50, 100])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for method in ("Raw-660", "Tucker-120", "Tucker-240", "HDMR-240"):
        mean = np.asarray(
            [low["aggregate"][fraction][method]["mae_mean"] for fraction in fractions]
        )
        sd = np.asarray(
            [
                low["aggregate"][fraction][method]["mae_sample_sd"]
                for fraction in fractions
            ]
        )
        ax.plot(x, mean, marker="o", label=method, color=COLORS[method])
        ax.fill_between(x, mean - sd, mean + sd, color=COLORS[method], alpha=0.15)
    ax.set_xlabel("Retained training load families (%)")
    ax.set_ylabel("Sample-weighted test MAE")
    ax.set_xticks(x)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, "repeated_low_data_five_seeds")


def geometry_figure(geometry: dict) -> None:
    folds = list(geometry["folds"])
    labels = [value.replace("_", "\n") for value in folds]
    x = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for method in ("Raw-660", "Tucker-240", "HDMR-240"):
        values = [
            geometry["by_fold"][fold]["methods"][method]["mae"] for fold in folds
        ]
        ax.plot(x, values, marker="o", label=method, color=COLORS[method])
    ax.set_xticks(x, labels)
    ax.set_ylabel("Held-out geometry MAE")
    ax.set_xlabel("Outer held-out geometry stratum")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    save_figure(fig, "six_fold_geometry_logo")


def tensorization_figure(tensorization: dict) -> None:
    labels = list(tensorization["outcomes"])
    display = [
        "11×10",
        "10×11",
        "5×22",
        "2×55",
        "Random\n11×10",
    ]
    values = [
        tensorization["outcomes"][label]["240"]["test_K1_metrics"]["mae"]
        for label in labels
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    colors = ["#08589e"] + ["#74a9cf"] * 3 + ["#d7301f"]
    ax.bar(display, values, color=colors)
    ax.axhline(values[0], color="#333333", linestyle="--", linewidth=1)
    ax.set_ylabel("Grouped test MAE (Tucker-240)")
    ax.set_xlabel("Node-sequence tensorization")
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, "tensorization_shape_ablation")


def confirmatory_figure(confirmatory: dict) -> None:
    folds = sorted(confirmatory["by_fold"], key=int)
    x = np.arange(1, len(folds) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for method in ("Raw-660", "Tucker-240", "HDMR-240", "PCA-240"):
        values = [
            confirmatory["by_fold"][fold]["methods"][method]["mae"]
            for fold in folds
        ]
        ax.plot(x, values, marker="o", label=method, color=COLORS[method])
    ax.set_xticks(x)
    ax.set_xlabel("Confirmatory outer load-family fold")
    ax.set_ylabel("Outer-fold MAE")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, "confirmatory_grouped_five_fold")


def main() -> None:
    low = load(RESULTS / "repeated_low_data_five_subset_seeds.json")
    geometry = load(
        RESULTS / "geometry_logo" / "geometry_logo_six_fold_summary.json"
    )
    tensorization = load(RESULTS / "tensorization_shape_ablation.json")
    confirmatory = load(
        RESULTS
        / "confirmatory_grouped_cv"
        / "confirmatory_grouped_cv_summary.json"
    )
    low_data_figure(low)
    geometry_figure(geometry)
    tensorization_figure(tensorization)
    confirmatory_figure(confirmatory)

    low5 = low["aggregate"]["0.05"]
    cv = confirmatory["fold_macro"]
    pooled = confirmatory["pooled_out_of_fold"]
    geometry_macro = geometry["fold_macro"]
    tensor = tensorization["outcomes"]
    lines = [
        "# Additional reviewer-aligned experiments",
        "",
        "HMD is excluded from the manuscript experiment line. This package reports "
        "only Raw, Tucker, HDMR, EMPR and the PCA negative control.",
        "",
        "## 1. Repeated nested-family low-data audit",
        "",
        "Five independent training-family subset seeds were used. Fractions are "
        "nested within each seed, and all scalers, bases and component allocations "
        "were refitted for every subset.",
        "",
        "| Method | 5% MAE, mean ± SD | 10% MAE | 25% MAE | 50% MAE | 100% MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in ("Raw-660", "Tucker-120", "Tucker-240", "HDMR-240"):
        values = []
        for fraction in ("0.05", "0.10", "0.25", "0.50", "1.00"):
            item = low["aggregate"][fraction][method]
            values.append(f"{item['mae_mean']:.3f} ± {item['mae_sample_sd']:.3f}")
        lines.append(f"| {method} | " + " | ".join(values) + " |")
    tucker5 = low5["Tucker-120"]["paired_hierarchical_method_minus_raw"]
    hdmr5 = low5["HDMR-240"]["paired_hierarchical_method_minus_raw"]
    lines.extend(
        [
            "",
            f"At 5%, Tucker-120 minus Raw has 95% interval "
            f"[{tucker5['ci95'][0]:.3f}, {tucker5['ci95'][1]:.3f}]; HDMR-240 "
            f"minus Raw has [{hdmr5['ci95'][0]:.3f}, {hdmr5['ci95'][1]:.3f}]. "
            "Tucker-240 is consistently over-capacity at 5%.",
            "",
            "## 2. Six-fold leave-one-geometry-stratum-out",
            "",
            "| Method | Fold-macro MAE, mean ± SD | Pooled out-of-fold MAE |",
            "|---|---:|---:|",
        ]
    )
    for method in (
        "Tucker-240",
        "Tucker-120",
        "Raw-660",
        "HDMR-240",
        "EMPR-240",
        "PCA-240",
    ):
        lines.append(
            f"| {method} | {geometry_macro[method]['mae_mean']:.3f} ± "
            f"{geometry_macro[method]['mae_sample_sd']:.3f} | "
            f"{geometry['pooled_out_of_fold'][method]['mae']:.3f} |"
        )
    hdmr_geometry = geometry["paired_hierarchical_bootstrap"][
        "HDMR-240_minus_Raw-660"
    ]
    lines.extend(
        [
            "",
            "The earlier HDMR advantage on held-out `Holes_HC` does not "
            "generalize to every geometry. Across all six domains, HDMR minus Raw "
            f"is {hdmr_geometry['fold_family_macro_difference']:+.3f}, 95% "
            f"interval [{hdmr_geometry['hierarchical_95pct_CI'][0]:.3f}, "
            f"{hdmr_geometry['hierarchical_95pct_CI'][1]:.3f}].",
            "",
            "## 3. Tensorization sensitivity",
            "",
            "| Layout | Tucker-120 MAE | Tucker-240 MAE |",
            "|---|---:|---:|",
        ]
    )
    for label, display in (
        ("current_11x10", "Current 11×10"),
        ("reshape_10x11", "Sequential reshape 10×11"),
        ("reshape_5x22", "Sequential reshape 5×22"),
        ("reshape_2x55", "Sequential reshape 2×55"),
        ("fixed_random_permutation_11x10", "Fixed random permutation 11×10"),
    ):
        lines.append(
            f"| {display} | {tensor[label]['120']['test_K1_metrics']['mae']:.3f} "
            f"| {tensor[label]['240']['test_K1_metrics']['mae']:.3f} |"
        )
    random_comparison = tensorization["paired_family_bootstrap_at_240"][
        "fixed_random_permutation_11x10_minus_current_11x10"
    ]
    lines.extend(
        [
            "",
            "Random permutation degrades family-macro MAE by "
            f"{random_comparison['a_minus_b_family_macro_mae']:+.3f}, 95% "
            f"interval [{random_comparison['ci95_low']:.3f}, "
            f"{random_comparison['ci95_high']:.3f}]. Node ordering therefore "
            "matters. The physical coordinate-sorted/polar predictive test remains "
            "blocked because only eight families have recovered coordinates and "
            "this machine has no Abaqus `odbAccess` runtime.",
            "",
            "## 4. Prospectively specified confirmatory grouped CV",
            "",
            "| Method | Fold-macro MAE, mean ± SD | Pooled MAE | Pooled RMSE | Pooled R² |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in (
        "Tucker-240",
        "Raw-660",
        "HDMR-240",
        "Tucker-120",
        "EMPR-240",
        "PCA-240",
    ):
        lines.append(
            f"| {method} | {cv[method]['mae_mean']:.3f} ± "
            f"{cv[method]['mae_sample_sd']:.3f} | {pooled[method]['mae']:.3f} "
            f"| {pooled[method]['rmse']:.3f} | {pooled[method]['r2']:.6f} |"
        )
    comparisons = confirmatory["primary_comparisons"]
    lines.extend(
        [
            "",
            "- Tucker-240 minus Raw-660: "
            f"{comparisons['Tucker-240_minus_Raw-660']['observed_fold_family_macro_difference']:+.3f}, "
            f"95% interval {comparisons['Tucker-240_minus_Raw-660']['hierarchical_95pct_CI']}.",
            "- HDMR-240 minus Raw-660: "
            f"{comparisons['HDMR-240_minus_Raw-660']['observed_fold_family_macro_difference']:+.3f}, "
            f"95% interval {comparisons['HDMR-240_minus_Raw-660']['hierarchical_95pct_CI']}.",
            "- PCA-240 minus Tucker-240: "
            f"{comparisons['PCA-240_minus_Tucker-240']['observed_fold_family_macro_difference']:+.3f}, "
            f"Holm-adjusted p={comparisons['PCA-240_minus_Tucker-240']['holm_adjusted_p']:.4f}.",
            "",
            "## 5. Tail risk on pooled confirmatory outer-fold predictions",
            "",
            "| Method | Bias | P95 | P99 | Maximum | Underprediction rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("Raw-660", "Tucker-240", "HDMR-240"):
        item = pooled[method]
        lines.append(
            f"| {method} | {item['bias']:.3f} | "
            f"{item['p95_absolute_error']:.3f} | "
            f"{item['p99_absolute_error']:.3f} | "
            f"{item['maximum_absolute_error']:.3f} | "
            f"{100 * item['underprediction_rate']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## 6. Dimensionality and measured runtime",
            "",
            "| Representation | Per-sample model input | Reduction vs Raw | Shared metadata note |",
            "|---|---:|---:|---|",
            "| Raw | 660 | 0% | No decomposition basis |",
            "| Tucker-120 | 120 | 81.8% | Train-only shared mode bases |",
            "| Tucker-240 | 240 | 63.6% | Train-only shared mode bases |",
            "| HDMR-240 | 240 | 63.6% | Train-only shared pair bases |",
            "| PCA-240 | 240 | 63.6% | Shared 660×240 PCA basis |",
            "",
            "These percentages describe **model-input dimensionality**, not "
            "end-to-end stored dataset size. Shared bases and preprocessing "
            "metadata must be reported separately for a storage claim.",
            "",
            "Measured wall-clock times on this computer:",
            "",
            "- repeated low-data audit, 25 subsets × 4 methods: 231.7 s;",
            "- tensorization audit, 5 layouts × 2 budgets: 39.4 s;",
            "- six-geometry audit per fold: Raw 8.8 s plus all four compact "
            "method families 33.7 s;",
            "- confirmatory grouped CV per fold: Raw 8.5 s plus all four compact "
            "method families 32.2 s.",
            "",
            "## Final supported claims",
            "",
            "1. Tucker-240 repeatedly preserves Raw-level grouped accuracy with "
            "63.6% fewer model-input coefficients.",
            "2. Tucker-120 and HDMR-240 improve prediction under severe training-"
            "family scarcity; Tucker-120 is the stronger low-budget Tucker point.",
            "3. HDMR's distribution-shift benefit is domain-dependent: strong for "
            "angle extrapolation and held-out `Holes_HC`, but not universal across "
            "all geometry strata.",
            "4. PCA does not reproduce the compact structured-representation "
            "performance, so dimensionality reduction alone is insufficient.",
            "5. Tensorization matters. A physically validated full polar predictive "
            "experiment remains necessary before claiming that the current 11×10 "
            "layout preserves physical neighbourhood.",
            "",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
