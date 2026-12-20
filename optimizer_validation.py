#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Final optimizer validation for the 21-day synthetic seedling experiment.

Compares Powell and L-BFGS on identical simulated datasets.

Primary outputs:
- Fit success and convergence
- Warning and boundary variance rates
- Treatment-effect bias and empirical variability
- Model-based SE calibration
- Type I error and confidence-interval coverage
- Monte Carlo standard errors
- Paired optimizer estimate differences

All treatment effects use Additive - Water orientation.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from scipy.stats import norm

import monte_carlo_validation as mc


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = "seedling_study_data"

OUTPUT_DIR = Path(
    "seedling_simulated_outputs/optimizer_validation"
)

REPLICATES = 1000

BASE_SEED = 20261220

EFFECTS = [
    0.0,
    0.5,
    1.0,
    2.0,
    3.0
]

MISSING_RATE = 0.01

OPTIMIZERS = [
    "powell",
    "lbfgs"
]

MAXITER = 1000

ALPHA = 0.05

BOUNDARY_TOLERANCE = 1e-6

Z_CRITICAL = norm.ppf(1 - ALPHA / 2)


# ============================================================
# UTILITIES
# ============================================================

def safe_float(value):
    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except (TypeError, ValueError):
        return np.nan


def extract_retval(retvals, *keys):

    if not isinstance(retvals, dict):
        return np.nan

    for key in keys:

        if key not in retvals:
            continue

        value = retvals[key]

        if np.isscalar(value):
            return safe_float(value)

    return np.nan


def extract_gradient_norm(retvals):

    if not isinstance(retvals, dict):
        return np.nan

    gradient = retvals.get("gopt")

    if gradient is None:
        return np.nan

    try:
        return float(
            np.linalg.norm(
                np.asarray(gradient, dtype=float)
            )
        )

    except (TypeError, ValueError):
        return np.nan


def monte_carlo_se(proportion, n):

    if n <= 0 or not np.isfinite(proportion):
        return np.nan

    return np.sqrt(
        proportion * (1 - proportion) / n
    )


# ============================================================
# MODEL FITTING
# ============================================================

def fit_with_optimizer(data, optimizer):

    analysis = mc.prepare_analysis_data(data)

    model = smf.mixedlm(
        f"height_day21_mm ~ {mc.TREATMENT_FORMULA} "
        "+ baseline_centered",
        data=analysis,
        groups=analysis["block_id"],
        re_formula="1",
        vc_formula={
            "tray": "0 + C(tray_id)"
        }
    )

    captured = []

    try:

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            fit = model.fit(
                reml=True,
                method=optimizer,
                maxiter=MAXITER,
                disp=False,
                full_output=True
            )

            captured = caught

        warning_messages = [
            str(item.message)
            for item in captured
        ]

        warning_categories = sorted({
            item.category.__name__
            for item in captured
        })

        retvals = getattr(
            fit,
            "mle_retvals",
            {}
        )

        # Variance components.
        block_variance = np.nan

        try:
            block_variance = safe_float(
                fit.cov_re.iloc[0, 0]
            )
        except (AttributeError, IndexError, TypeError):
            pass

        tray_variance = np.nan

        try:

            vcomp = np.asarray(
                fit.vcomp,
                dtype=float
            )

            if len(vcomp):
                tray_variance = safe_float(vcomp[0])

        except (AttributeError, TypeError, ValueError):
            pass

        residual_variance = safe_float(
            fit.scale
        )

        # Model coefficient is Water - Additive.
        # Convert to Additive - Water.
        coefficient = safe_float(
            fit.params[mc.TREATMENT_TERM]
        )

        estimate = -coefficient

        se = safe_float(
            fit.bse[mc.TREATMENT_TERM]
        )

        # Normal-reference inference, consistent with
        # the existing MixedLM inference convention.
        if np.isfinite(se) and se > 0:

            z_statistic = estimate / se

            p_value = 2 * norm.sf(
                abs(z_statistic)
            )

            ci_low = estimate - Z_CRITICAL * se
            ci_high = estimate + Z_CRITICAL * se

        else:

            z_statistic = np.nan
            p_value = np.nan
            ci_low = np.nan
            ci_high = np.nan

        return {

            "fit_success": True,

            "converged": bool(fit.converged),

            "estimate": estimate,

            "se": se,

            "z_statistic": z_statistic,

            "p_value": p_value,

            "ci_low": ci_low,

            "ci_high": ci_high,

            "block_variance": block_variance,

            "tray_variance": tray_variance,

            "residual_variance": residual_variance,

            "log_likelihood": safe_float(fit.llf),

            "iterations": extract_retval(
                retvals,
                "iterations",
                "nit"
            ),

            "function_calls": extract_retval(
                retvals,
                "fcalls",
                "nfev"
            ),

            "warnflag": extract_retval(
                retvals,
                "warnflag"
            ),

            "gradient_norm": extract_gradient_norm(
                retvals
            ),

            "warning_count": len(captured),

            "warning_categories": "; ".join(
                warning_categories
            ),

            "warning_messages": " || ".join(
                warning_messages
            ),

            "error": None,

            "n": len(analysis),

            "n_trays": analysis["tray_id"].nunique(),

            "n_blocks": analysis["block_id"].nunique(),

            "block_boundary": (
                np.isfinite(block_variance)
                and block_variance <= BOUNDARY_TOLERANCE
            ),

            "tray_boundary": (
                np.isfinite(tray_variance)
                and tray_variance <= BOUNDARY_TOLERANCE
            )

        }

    except Exception as exc:

        warning_messages = [
            str(item.message)
            for item in captured
        ]

        warning_categories = sorted({
            item.category.__name__
            for item in captured
        })

        return {

            "fit_success": False,

            "converged": False,

            "estimate": np.nan,

            "se": np.nan,

            "z_statistic": np.nan,

            "p_value": np.nan,

            "ci_low": np.nan,

            "ci_high": np.nan,

            "block_variance": np.nan,

            "tray_variance": np.nan,

            "residual_variance": np.nan,

            "log_likelihood": np.nan,

            "iterations": np.nan,

            "function_calls": np.nan,

            "warnflag": np.nan,

            "gradient_norm": np.nan,

            "warning_count": len(captured),

            "warning_categories": "; ".join(
                warning_categories
            ),

            "warning_messages": " || ".join(
                warning_messages
            ),

            "error": repr(exc),

            "n": 0,

            "n_trays": 0,

            "n_blocks": 0,

            "block_boundary": False,

            "tray_boundary": False

        }


# ============================================================
# INFERENCE SUMMARY
# ============================================================

def summarize_inference(group, true_effect, subset_name):

    valid = group.dropna(
        subset=[
            "estimate",
            "se",
            "p_value",
            "ci_low",
            "ci_high"
        ]
    ).copy()

    n = len(valid)

    if n == 0:
        return {
            "inference_subset": subset_name,
            "inference_n": 0
        }

    estimates = valid["estimate"]

    rejection = (
        valid["p_value"] < ALPHA
    )

    coverage = (
        (valid["ci_low"] <= true_effect)
        &
        (valid["ci_high"] >= true_effect)
    )

    rejection_rate = rejection.mean()
    coverage_rate = coverage.mean()

    empirical_sd = estimates.std(ddof=1)

    mean_se = valid["se"].mean()

    return {

        "inference_subset": subset_name,

        "inference_n": n,

        "mean_estimate": estimates.mean(),

        "bias": estimates.mean() - true_effect,

        "empirical_sd": empirical_sd,

        "mean_se": mean_se,

        "se_to_empirical_sd": (
            mean_se / empirical_sd
            if empirical_sd > 0
            else np.nan
        ),

        "rejection_rate": rejection_rate,

        "rejection_mcse": monte_carlo_se(
            rejection_rate,
            n
        ),

        "ci_coverage": coverage_rate,

        "coverage_mcse": monte_carlo_se(
            coverage_rate,
            n
        ),

        "mean_ci_width": (
            valid["ci_high"] - valid["ci_low"]
        ).mean(),

        "mean_n_complete": valid["n"].mean(),

        "mean_tray_clusters": valid["n_trays"].mean()

    }


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    allocation, registry = mc.load_design(
        INPUT_DIR
    )

    records = []

    total_datasets = (
        len(EFFECTS) * REPLICATES
    )

    print("=" * 82)
    print("FINAL OPTIMIZER INFERENCE VALIDATION")
    print("=" * 82)

    print(f"Replicates per effect: {REPLICATES}")
    print(f"Effects: {EFFECTS}")
    print(f"Optimizers: {OPTIMIZERS}")
    print(f"Missingness: {MISSING_RATE}")
    print(f"Total unique datasets: {total_datasets}")
    print(f"Total model fits: {total_datasets * len(OPTIMIZERS)}")

    print("Model: unchanged MixedLM")
    print("Inference: normal-reference Wald intervals")
    print("Treatment contrast: Additive - Water")

    print("=" * 82)

    for effect_index, effect in enumerate(EFFECTS):

        for replicate in range(REPLICATES):

            seed = (
                BASE_SEED
                + effect_index * 10_000_000
                + replicate
            )

            data = mc.simulate_one(
                allocation,
                registry,
                effect,
                seed,
                MISSING_RATE
            )

            # Both optimizers receive the exact same dataset.
            for optimizer in OPTIMIZERS:

                result = fit_with_optimizer(
                    data,
                    optimizer
                )

                records.append({

                    "true_effect": effect,

                    "replicate": replicate,

                    "seed": seed,

                    "optimizer": optimizer,

                    **result

                })

        print(
            f"Effect {effect:.2f} mm completed: "
            f"{replicate + 1}/{REPLICATES} datasets"
        )

    raw = pd.DataFrame(records)

    raw_path = (
        OUTPUT_DIR / "optimizer_validation_raw.csv"
    )

    raw.to_csv(
        raw_path,
        index=False
    )

    # ========================================================
    # FIT AND CONVERGENCE SUMMARY
    # ========================================================

    fit_summary = (
        raw.groupby(["true_effect", "optimizer"])
        .agg(

            attempted=("fit_success", "size"),

            fit_successes=("fit_success", "sum"),

            converged_fits=("converged", "sum"),

            warning_fits=(
                "warning_count",
                lambda x: (x > 0).sum()
            ),

            block_boundary_fits=(
                "block_boundary",
                "sum"
            ),

            tray_boundary_fits=(
                "tray_boundary",
                "sum"
            ),

            mean_iterations=("iterations", "mean"),

            mean_function_calls=("function_calls", "mean"),

            mean_gradient_norm=("gradient_norm", "mean")

        )
        .reset_index()
    )

    fit_summary["fit_success_rate"] = (
        fit_summary["fit_successes"]
        / fit_summary["attempted"]
    )

    fit_summary["convergence_rate_all"] = (
        fit_summary["converged_fits"]
        / fit_summary["attempted"]
    )

    fit_summary["convergence_rate_successful"] = (
        fit_summary["converged_fits"]
        / fit_summary["fit_successes"]
    )

    fit_summary["warning_rate"] = (
        fit_summary["warning_fits"]
        / fit_summary["attempted"]
    )

    fit_summary["block_boundary_rate"] = (
        fit_summary["block_boundary_fits"]
        / fit_summary["fit_successes"]
    )

    fit_summary["tray_boundary_rate"] = (
        fit_summary["tray_boundary_fits"]
        / fit_summary["fit_successes"]
    )

    fit_summary.to_csv(
        OUTPUT_DIR / "optimizer_fit_summary.csv",
        index=False
    )

    # ========================================================
    # INFERENCE: ALL SUCCESSFUL FITS AND CONVERGED FITS
    # ========================================================

    inference_records = []

    for (effect, optimizer), group in raw.groupby(
        ["true_effect", "optimizer"]
    ):

        successful = group.loc[
            group["fit_success"]
        ]

        converged = group.loc[
            group["fit_success"]
            & group["converged"]
        ]

        for subset_name, subset in [
            ("all_successful", successful),
            ("converged_only", converged)
        ]:

            summary = summarize_inference(
                subset,
                effect,
                subset_name
            )

            inference_records.append({

                "true_effect": effect,

                "optimizer": optimizer,

                **summary

            })

    inference_summary = pd.DataFrame(
        inference_records
    )

    inference_summary.to_csv(
        OUTPUT_DIR / "optimizer_inference_summary.csv",
        index=False
    )

    # ========================================================
    # PAIRED ESTIMATE AGREEMENT
    # ========================================================

    estimates = raw.pivot_table(

        index=[
            "true_effect",
            "replicate",
            "seed"
        ],

        columns="optimizer",

        values="estimate",

        aggfunc="first"

    ).reset_index()

    estimates.columns.name = None

    if set(OPTIMIZERS).issubset(estimates.columns):

        paired = estimates.dropna(
            subset=OPTIMIZERS
        ).copy()

        paired["powell_minus_lbfgs"] = (
            paired["powell"] - paired["lbfgs"]
        )

        paired["absolute_difference"] = (
            paired["powell_minus_lbfgs"].abs()
        )

        paired.to_csv(
            OUTPUT_DIR / "optimizer_paired_estimates.csv",
            index=False
        )

        paired_summary = (
            paired.groupby("true_effect")
            .agg(

                paired_n=("absolute_difference", "size"),

                mean_signed_difference=(
                    "powell_minus_lbfgs",
                    "mean"
                ),

                mean_absolute_difference=(
                    "absolute_difference",
                    "mean"
                ),

                median_absolute_difference=(
                    "absolute_difference",
                    "median"
                ),

                p95_absolute_difference=(
                    "absolute_difference",
                    lambda x: x.quantile(0.95)
                ),

                maximum_absolute_difference=(
                    "absolute_difference",
                    "max"
                )

            )
            .reset_index()
        )

        paired_summary.to_csv(
            OUTPUT_DIR / "optimizer_paired_summary.csv",
            index=False
        )

    # ========================================================
    # WARNING SUMMARY
    # ========================================================

    warning_summary = (

        raw.groupby(
            [
                "true_effect",
                "optimizer",
                "warning_categories"
            ],
            dropna=False
        )

        .size()

        .reset_index(name="count")

        .sort_values(
            [
                "true_effect",
                "optimizer",
                "count"
            ],
            ascending=[
                True,
                True,
                False
            ]
        )

    )

    warning_summary.to_csv(
        OUTPUT_DIR / "optimizer_warning_summary.csv",
        index=False
    )

    # ========================================================
    # FAILED FITS
    # ========================================================

    failures = raw.loc[
        ~raw["fit_success"]
    ].copy()

    failures.to_csv(
        OUTPUT_DIR / "optimizer_failures.csv",
        index=False
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    print("\n" + "=" * 82)
    print("FIT AND CONVERGENCE SUMMARY")
    print("=" * 82)

    print(
        fit_summary[
            [
                "true_effect",
                "optimizer",
                "attempted",
                "fit_successes",
                "converged_fits",
                "fit_success_rate",
                "convergence_rate_all",
                "warning_rate",
                "block_boundary_rate",
                "tray_boundary_rate"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 82)
    print("INFERENCE SUMMARY")
    print("=" * 82)

    print(
        inference_summary.round(5).to_string(
            index=False
        )
    )

    if "paired_summary" in locals():

        print("\n" + "=" * 82)
        print("PAIRED OPTIMIZER AGREEMENT")
        print("=" * 82)

        print(
            paired_summary.round(7).to_string(
                index=False
            )
        )

    print("\n" + "=" * 82)
    print("OUTPUT FILES")
    print("=" * 82)

    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(path)

    print("\nValidation run completed.")


if __name__ == "__main__":
    main()
