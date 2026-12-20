#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CausalSeedsProject: Optimizer validation figures and LaTeX tables.

Run from:
    ~/Projects/CausalSeedsProject

Input:
    seedling_simulated_outputs/optimizer_validation/

Output:
    reports/extended/figures/
    reports/extended/tables/
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
INPUT = ROOT / "seedling_simulated_outputs" / "optimizer_validation"
OUT = ROOT / "reports" / "extended"
FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# LOAD INPUTS
# ---------------------------------------------------------------------

fit_path = INPUT / "optimizer_fit_summary.csv"
inference_path = INPUT / "optimizer_inference_summary.csv"
paired_path = INPUT / "optimizer_paired_summary.csv"

for path in [fit_path, inference_path, paired_path]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

fit = pd.read_csv(fit_path)
inference = pd.read_csv(inference_path)
paired = pd.read_csv(paired_path)

# Validate expected columns.
required_fit = [
    "true_effect", "optimizer", "attempted", "fit_successes",
    "converged_fits", "fit_success_rate", "convergence_rate_all",
    "warning_rate", "block_boundary_rate", "tray_boundary_rate"
]

required_inf = [
    "true_effect", "optimizer", "inference_subset", "inference_n",
    "mean_estimate", "bias", "empirical_sd", "mean_se",
    "se_to_empirical_sd", "rejection_rate", "rejection_mcse",
    "ci_coverage", "coverage_mcse", "mean_ci_width",
    "mean_n_complete", "mean_tray_clusters"
]

required_paired = [
    "true_effect", "paired_n", "mean_signed_difference",
    "mean_absolute_difference", "median_absolute_difference",
    "p95_absolute_difference", "maximum_absolute_difference"
]

for name, df, required in [
    ("fit summary", fit, required_fit),
    ("inference summary", inference, required_inf),
    ("paired summary", paired, required_paired)
]:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

# Primary inference analysis: all successful fits.
inf = inference[
    inference["inference_subset"] == "all_successful"
].copy()

if inf.empty:
    raise ValueError("No all_successful inference rows found.")

optimizers = [
    opt for opt in ["lbfgs", "powell"]
    if opt in fit["optimizer"].unique()
]

if len(optimizers) != 2:
    optimizers = sorted(fit["optimizer"].unique())

fit = fit.sort_values(["true_effect", "optimizer"])
inf = inf.sort_values(["true_effect", "optimizer"])
paired = paired.sort_values("true_effect")

# ---------------------------------------------------------------------
# PLOT CONFIGURATION
# ---------------------------------------------------------------------

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_plot(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close()


def optimizer_line_plot(
    data,
    metric,
    ylabel,
    title,
    filename,
    reference=None,
    ylim=None
):
    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    for optimizer in optimizers:
        subset = data[data["optimizer"] == optimizer].sort_values(
            "true_effect"
        )

        ax.plot(
            subset["true_effect"],
            subset[metric],
            marker="o",
            linewidth=1.8,
            label=optimizer.upper()
        )

    if reference is not None:
        ax.axhline(
            reference,
            linestyle="--",
            linewidth=1,
            color="black",
            alpha=0.7,
            label=f"Reference = {reference}"
        )

    ax.set_xlabel("True treatment effect (mm)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    if ylim is not None:
        ax.set_ylim(*ylim)

    save_plot(filename)


# ---------------------------------------------------------------------
# FIGURE 1: FIT SUCCESS
# ---------------------------------------------------------------------

optimizer_line_plot(
    fit,
    "fit_success_rate",
    "Fit success rate",
    "Successful model fits by optimizer",
    "fig01_fit_success",
    ylim=(0.90, 1.01)
)


# ---------------------------------------------------------------------
# FIGURE 2: CONVERGENCE
# ---------------------------------------------------------------------

optimizer_line_plot(
    fit,
    "convergence_rate_all",
    "Convergence rate",
    "Optimizer convergence rate",
    "fig02_convergence",
    ylim=(0.85, 1.01)
)


# ---------------------------------------------------------------------
# FIGURE 3: WARNINGS AND VARIANCE BOUNDARIES
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.2, 4.5))

for optimizer in optimizers:
    subset = fit[fit["optimizer"] == optimizer].sort_values(
        "true_effect"
    )

    ax.plot(
        subset["true_effect"],
        subset["warning_rate"],
        marker="o",
        label=f"{optimizer.upper()} warnings"
    )

    ax.plot(
        subset["true_effect"],
        subset["block_boundary_rate"],
        marker="s",
        linestyle="--",
        label=f"{optimizer.upper()} block boundary"
    )

ax.set_xlabel("True treatment effect (mm)")
ax.set_ylabel("Observed rate")
ax.set_title("Warnings and block-variance boundary estimates")
ax.grid(alpha=0.25)
ax.legend(frameon=False, ncol=2)

save_plot("fig03_warning_boundary")


# ---------------------------------------------------------------------
# FIGURE 4: MONTE CARLO BIAS
# ---------------------------------------------------------------------

optimizer_line_plot(
    inf,
    "bias",
    "Bias (mm)",
    "Monte Carlo bias by optimizer",
    "fig04_bias",
    reference=0
)


# ---------------------------------------------------------------------
# FIGURE 5: EMPIRICAL SD VS MODEL-BASED SE
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.2, 4.5))

for optimizer in optimizers:
    subset = inf[inf["optimizer"] == optimizer].sort_values(
        "true_effect"
    )

    ax.plot(
        subset["true_effect"],
        subset["empirical_sd"],
        marker="o",
        label=f"{optimizer.upper()} empirical SD"
    )

    ax.plot(
        subset["true_effect"],
        subset["mean_se"],
        marker="s",
        linestyle="--",
        label=f"{optimizer.upper()} mean SE"
    )

ax.set_xlabel("True treatment effect (mm)")
ax.set_ylabel("Standard deviation / SE (mm)")
ax.set_title("Empirical variability versus estimated standard error")
ax.grid(alpha=0.25)
ax.legend(frameon=False, ncol=2)

save_plot("fig05_sd_vs_se")


# ---------------------------------------------------------------------
# FIGURE 6: TYPE I ERROR AND POWER
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.2, 4.5))

for optimizer in optimizers:
    subset = inf[inf["optimizer"] == optimizer].sort_values(
        "true_effect"
    )

    ax.plot(
        subset["true_effect"],
        subset["rejection_rate"],
        marker="o",
        linewidth=1.8,
        label=optimizer.upper()
    )

ax.axhline(
    0.05,
    linestyle="--",
    color="black",
    linewidth=1,
    label="Nominal alpha = 0.05"
)

ax.set_xlabel("True treatment effect (mm)")
ax.set_ylabel("Rejection probability")
ax.set_title("Empirical Type I error and statistical power")
ax.set_ylim(-0.02, 1.02)
ax.grid(alpha=0.25)
ax.legend(frameon=False)

save_plot("fig06_rejection_power")


# ---------------------------------------------------------------------
# FIGURE 7: CONFIDENCE INTERVAL COVERAGE
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.2, 4.5))

for optimizer in optimizers:
    subset = inf[inf["optimizer"] == optimizer].sort_values(
        "true_effect"
    )

    ax.plot(
        subset["true_effect"],
        subset["ci_coverage"],
        marker="o",
        linewidth=1.8,
        label=optimizer.upper()
    )

ax.axhline(
    0.95,
    linestyle="--",
    color="black",
    linewidth=1,
    label="Nominal coverage = 0.95"
)

ax.set_xlabel("True treatment effect (mm)")
ax.set_ylabel("Coverage probability")
ax.set_title("Empirical coverage of nominal 95% confidence intervals")
ax.set_ylim(0.85, 1.01)
ax.grid(alpha=0.25)
ax.legend(frameon=False)

save_plot("fig07_coverage")


# ---------------------------------------------------------------------
# FIGURE 8: CONFIDENCE INTERVAL WIDTH
# ---------------------------------------------------------------------

optimizer_line_plot(
    inf,
    "mean_ci_width",
    "Mean 95% CI width (mm)",
    "Mean confidence interval width",
    "fig08_ci_width"
)


# ---------------------------------------------------------------------
# FIGURE 9: PAIRED OPTIMIZER AGREEMENT
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7.2, 4.5))

ax.plot(
    paired["true_effect"],
    paired["mean_absolute_difference"],
    marker="o",
    label="Mean absolute difference"
)

ax.plot(
    paired["true_effect"],
    paired["p95_absolute_difference"],
    marker="s",
    label="95th percentile absolute difference"
)

ax.plot(
    paired["true_effect"],
    paired["maximum_absolute_difference"],
    marker="^",
    label="Maximum absolute difference"
)

ax.set_xlabel("True treatment effect (mm)")
ax.set_ylabel("Absolute estimate difference (mm)")
ax.set_title("Paired L-BFGS versus Powell estimate disagreement")
ax.grid(alpha=0.25)
ax.legend(frameon=False)

save_plot("fig09_optimizer_agreement")


# ---------------------------------------------------------------------
# EXPORT TABLE DATA
# ---------------------------------------------------------------------

fit.to_csv(
    TAB / "optimizer_fit_summary.csv",
    index=False
)

inf.to_csv(
    TAB / "optimizer_inference_all_successful.csv",
    index=False
)

paired.to_csv(
    TAB / "optimizer_paired_summary.csv",
    index=False
)


def export_latex_table(data, filename, columns, headers, digits=3):
    table = data[columns].copy()

    for column in table.columns:
        if pd.api.types.is_numeric_dtype(table[column]):
            table[column] = table[column].map(
                lambda value: (
                    f"{value:.{digits}f}"
                    if pd.notna(value)
                    else "--"
                )
            )

    table.columns = headers

    latex = table.to_latex(
        index=False,
        escape=True,
        column_format="l" + "r" * (len(columns) - 1)
    )

    (TAB / filename).write_text(
        latex,
        encoding="utf-8"
    )


export_latex_table(
    inf,
    "table_inference.tex",
    [
        "true_effect",
        "optimizer",
        "bias",
        "empirical_sd",
        "mean_se",
        "rejection_rate",
        "ci_coverage",
        "mean_ci_width"
    ],
    [
        "True effect",
        "Optimizer",
        "Bias",
        "Empirical SD",
        "Mean SE",
        "Rejection",
        "Coverage",
        "Mean CI width"
    ]
)

export_latex_table(
    fit,
    "table_fit.tex",
    [
        "true_effect",
        "optimizer",
        "fit_success_rate",
        "convergence_rate_all",
        "warning_rate",
        "block_boundary_rate",
        "tray_boundary_rate"
    ],
    [
        "True effect",
        "Optimizer",
        "Fit success",
        "Convergence",
        "Warnings",
        "Block boundary",
        "Tray boundary"
    ]
)

export_latex_table(
    paired,
    "table_paired.tex",
    [
        "true_effect",
        "paired_n",
        "mean_absolute_difference",
        "p95_absolute_difference",
        "maximum_absolute_difference"
    ],
    [
        "True effect",
        "Paired N",
        "Mean absolute diff.",
        "95th percentile",
        "Maximum"
    ]
)


# ---------------------------------------------------------------------
# FINISH
# ---------------------------------------------------------------------

print("=" * 75)
print("OPTIMIZER VALIDATION FIGURES AND TABLES GENERATED")
print("=" * 75)
print(f"Figures: {FIG}")
print(f"Tables:  {TAB}")
print()
print("Generated figures:")
for path in sorted(FIG.glob("*.pdf")):
    print(f"  {path.name}")

print()
print("Generated LaTeX tables:")
for path in sorted(TAB.glob("*.tex")):
    print(f"  {path.name}")

print()
print("Next:")
print("  latexmk -pdf -interaction=nonstopmode -halt-on-error "
      "reports/extended/main.tex")
