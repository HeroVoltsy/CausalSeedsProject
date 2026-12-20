#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare MixedLM optimizers on identical synthetic datasets.

The model specification and DGP remain unchanged.
This is a numerical diagnostic, not a new primary analysis.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import monte_carlo_validation as mc
from statsmodels.tools.sm_exceptions import ConvergenceWarning


INPUT_DIR = "seedling_study_data"
OUTPUT_DIR = Path(
    "seedling_simulated_outputs/optimizer_comparison"
)

REPLICATES = 100
BASE_SEED = 20261220
EFFECTS = [0.0, 0.5, 1.0, 2.0, 3.0]
MISSING_RATE = 0.01

OPTIMIZERS = ["lbfgs", "bfgs", "cg", "powell"]


def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def extract_retval(retvals, *keys):
    if not isinstance(retvals, dict):
        return np.nan

    for key in keys:
        if key in retvals:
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
        return float(np.linalg.norm(np.asarray(gradient, dtype=float)))
    except (TypeError, ValueError):
        return np.nan


def fit_with_optimizer(data, optimizer):
    analysis = mc.prepare_analysis_data(data)

    model = smf.mixedlm(
        f"height_day21_mm ~ {mc.TREATMENT_FORMULA} "
        "+ baseline_centered",
        data=analysis,
        groups=analysis["block_id"],
        re_formula="1",
        vc_formula={"tray": "0 + C(tray_id)"}
    )

    captured = []

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            fit = model.fit(
                reml=True,
                method=optimizer,
                maxiter=1000,
                disp=False,
                full_output=True
            )

            captured = caught

        warning_messages = [
            str(item.message) for item in captured
        ]
        warning_categories = sorted({
            item.category.__name__ for item in captured
        })

        retvals = getattr(fit, "mle_retvals", {})

        block_variance = np.nan
        try:
            block_variance = safe_float(
                fit.cov_re.iloc[0, 0]
            )
        except (AttributeError, IndexError, TypeError):
            pass

        tray_variance = np.nan
        try:
            vcomp = np.asarray(fit.vcomp, dtype=float)
            if len(vcomp):
                tray_variance = safe_float(vcomp[0])
        except (AttributeError, TypeError, ValueError):
            pass

        treatment_coefficient = safe_float(
            fit.params[mc.TREATMENT_TERM]
        )

        # Convert Water - Additive to Additive - Water.
        estimate = -treatment_coefficient

        se = safe_float(fit.bse[mc.TREATMENT_TERM])

        return {
            "fit_success": True,
            "converged": bool(fit.converged),
            "estimate": estimate,
            "se": se,
            "block_variance": block_variance,
            "tray_variance": tray_variance,
            "residual_variance": safe_float(fit.scale),
            "log_likelihood": safe_float(fit.llf),
            "iterations": extract_retval(
                retvals, "iterations", "nit"
            ),
            "function_calls": extract_retval(
                retvals, "fcalls", "nfev"
            ),
            "warnflag": extract_retval(
                retvals, "warnflag"
            ),
            "gradient_norm": extract_gradient_norm(retvals),
            "warning_count": len(captured),
            "warning_categories": "; ".join(warning_categories),
            "warning_messages": " || ".join(warning_messages),
            "error": None,
            "n": len(analysis)
        }

    except Exception as exc:
        warning_messages = [
            str(item.message) for item in captured
        ]

        return {
            "fit_success": False,
            "converged": False,
            "estimate": np.nan,
            "se": np.nan,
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
                sorted({w.category.__name__ for w in captured})
            ),
            "warning_messages": " || ".join(warning_messages),
            "error": repr(exc),
            "n": 0
        }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    allocation, registry = mc.load_design(INPUT_DIR)

    records = []

    print("=" * 78)
    print("MIXED MODEL OPTIMIZER COMPARISON")
    print("=" * 78)
    print(f"Replicates per effect: {REPLICATES}")
    print(f"Effects: {EFFECTS}")
    print(f"Optimizers: {OPTIMIZERS}")
    print("Identical simulated dataset used across optimizers.")
    print("=" * 78)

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

            for optimizer in OPTIMIZERS:
                result = fit_with_optimizer(data, optimizer)

                records.append({
                    "true_effect": effect,
                    "replicate": replicate,
                    "seed": seed,
                    "optimizer": optimizer,
                    **result
                })

        print(
            f"Effect {effect:.2f}: "
            f"{REPLICATES}/{REPLICATES} datasets completed"
        )

    raw = pd.DataFrame(records)

    raw_path = OUTPUT_DIR / "optimizer_raw_results.csv"
    raw.to_csv(raw_path, index=False)

    successful = raw.loc[raw["fit_success"]].copy()

    summary = (
        successful.groupby(["true_effect", "optimizer"])
        .agg(
            fits=("fit_success", "size"),
            converged=("converged", "sum"),
            mean_estimate=("estimate", "mean"),
            sd_estimate=("estimate", "std"),
            mean_se=("se", "mean"),
            mean_block_variance=("block_variance", "mean"),
            mean_tray_variance=("tray_variance", "mean"),
            mean_residual_variance=("residual_variance", "mean"),
            mean_iterations=("iterations", "mean"),
            median_iterations=("iterations", "median"),
            mean_function_calls=("function_calls", "mean"),
            mean_gradient_norm=("gradient_norm", "mean"),
            warning_rate=("warning_count", lambda x: (x > 0).mean())
        )
        .reset_index()
    )

    summary["convergence_rate"] = (
        summary["converged"] / summary["fits"]
    )

    summary_path = OUTPUT_DIR / "optimizer_summary.csv"
    summary.to_csv(summary_path, index=False)

    warning_summary = (
        raw.groupby(["true_effect", "optimizer", "warning_categories"])
        .size()
        .reset_index(name="count")
        .sort_values(
            ["true_effect", "optimizer", "count"],
            ascending=[True, True, False]
        )
    )

    warning_path = OUTPUT_DIR / "optimizer_warning_summary.csv"
    warning_summary.to_csv(warning_path, index=False)

    paired = raw.pivot_table(
        index=["true_effect", "replicate", "seed"],
        columns="optimizer",
        values="estimate",
        aggfunc="first"
    ).reset_index()

    paired_path = OUTPUT_DIR / "optimizer_paired_estimates.csv"
    paired.to_csv(paired_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\nOPTIMIZER SUMMARY")
    print(summary.round(4).to_string(index=False))

    print("\nWARNING SUMMARY")
    print(warning_summary.to_string(index=False))

    print("\nOUTPUTS")
    print(raw_path)
    print(summary_path)
    print(warning_path)
    print(paired_path)


if __name__ == "__main__":
    main()
