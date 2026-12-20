#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Instrumented mixed-model convergence diagnostic.

Reuses the existing Monte Carlo DGP and design.
Runs the mixed model only, recording optimizer diagnostics.

Does not modify monte_carlo_validation.py.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import monte_carlo_validation as mc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose mixed-model convergence."
    )

    parser.add_argument(
        "--input-dir",
        default="seedling_study_data"
    )

    parser.add_argument(
        "--output-dir",
        default="seedling_simulated_outputs/mixed_model_diagnostics"
    )

    parser.add_argument(
        "--replicates",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261220
    )

    parser.add_argument(
        "--effects",
        type=float,
        nargs="+",
        default=[0.0, 0.5, 1.0, 2.0, 3.0]
    )

    parser.add_argument(
        "--growth-missing-rate",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--optimizer",
        default="lbfgs"
    )

    parser.add_argument(
        "--maxiter",
        type=int,
        default=500
    )

    return parser.parse_args()


def safe_float(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def extract_retval(retvals, key):
    if not isinstance(retvals, dict):
        return None
    return retvals.get(key)


def diagnostic_fit(data, optimizer, maxiter):
    """
    Fit the existing mixed model while retaining warnings,
    optimizer return values, and variance components.
    """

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

    fit = None
    exception_text = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        try:
            fit = model.fit(
                reml=True,
                method=optimizer,
                maxiter=maxiter,
                disp=False
            )
        except Exception as exc:
            exception_text = (
                f"{type(exc).__name__}: {exc}"
            )

        captured = [
            {
                "category": warning.category.__name__,
                "message": str(warning.message)
            }
            for warning in caught
        ]

    warning_categories = sorted({
        item["category"] for item in captured
    })

    warning_messages = sorted({
        item["message"] for item in captured
    })

    base = {
        "fit_success": fit is not None,
        "converged": False,
        "exception": exception_text,
        "optimizer": optimizer,
        "maxiter": maxiter,
        "n": len(analysis),
        "n_endpoint": len(data),
        "warning_count": len(captured),
        "warning_categories": "; ".join(warning_categories),
        "warning_messages": " || ".join(warning_messages),
        "block_variance": np.nan,
        "tray_variance": np.nan,
        "residual_variance": np.nan,
        "estimate": np.nan,
        "se": np.nan,
        "p": np.nan,
        "lower": np.nan,
        "upper": np.nan,
        "iterations": np.nan,
        "function_calls": np.nan,
        "optimizer_warnflag": np.nan,
        "optimizer_retvals": None,
    }

    if fit is None:
        return base

    try:
        retvals = getattr(fit, "mle_retvals", None)

        base["converged"] = bool(fit.converged)

        base["iterations"] = extract_retval(
            retvals, "iterations"
        )

        base["function_calls"] = extract_retval(
            retvals, "fcalls"
        )

        base["optimizer_warnflag"] = extract_retval(
            retvals, "warnflag"
        )

        if isinstance(retvals, dict):
            base["optimizer_retvals"] = json.dumps(
                {
                    str(k): (
                        v.tolist()
                        if isinstance(v, np.ndarray)
                        else v.item()
                        if isinstance(v, np.generic)
                        else v
                    )
                    for k, v in retvals.items()
                },
                default=str
            )

        # Random intercept variance for block.
        cov_re = fit.cov_re

        if hasattr(cov_re, "iloc") and cov_re.size:
            base["block_variance"] = safe_float(
                cov_re.iloc[0, 0]
            )

        # Variance components: tray is the only component.
        vcomp = getattr(fit, "vcomp", None)

        if vcomp is not None and len(vcomp) > 0:
            base["tray_variance"] = safe_float(
                vcomp[0]
            )

        base["residual_variance"] = safe_float(
            fit.scale
        )

        ci = fit.conf_int().loc[
            mc.TREATMENT_TERM
        ]

        contrast = mc.convert_contrast(
            fit.params[mc.TREATMENT_TERM],
            ci.iloc[0],
            ci.iloc[1]
        )

        base.update({
            "estimate": contrast["estimate"],
            "lower": contrast["lower"],
            "upper": contrast["upper"],
            "se": safe_float(
                fit.bse[mc.TREATMENT_TERM]
            ),
            "p": safe_float(
                fit.pvalues[mc.TREATMENT_TERM]
            ),
        })

    except Exception as exc:
        base["extraction_error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return base


def build_summaries(raw):
    successful = raw.loc[
        raw["fit_success"]
    ].copy()

    convergence_rows = []

    for effect, group in raw.groupby("true_effect"):
        n = len(group)

        convergence_rows.append({
            "true_effect_mm": effect,
            "replicates": n,
            "fit_successes": int(group["fit_success"].sum()),
            "converged": int(group["converged"].sum()),
            "nonconverged": int(
                (group["fit_success"] & ~group["converged"]).sum()
            ),
            "convergence_rate": group["converged"].mean(),
            "any_warning_rate": (
                group["warning_count"].gt(0).mean()
            ),
        })

    variance_summary = (
        successful.groupby(
            ["true_effect", "converged"],
            dropna=False
        )
        .agg(
            n=("fit_success", "size"),
            mean_block_variance=("block_variance", "mean"),
            median_block_variance=("block_variance", "median"),
            mean_tray_variance=("tray_variance", "mean"),
            median_tray_variance=("tray_variance", "median"),
            mean_residual_variance=("residual_variance", "mean"),
            mean_estimate=("estimate", "mean"),
            sd_estimate=("estimate", "std"),
            mean_se=("se", "mean"),
        )
        .reset_index()
    )

    warning_rows = (
        raw.groupby(
            ["true_effect", "warning_categories", "warning_messages"],
            dropna=False
        )
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    optimizer_rows = (
        successful.groupby(
            ["true_effect", "converged"]
        )
        .agg(
            n=("fit_success", "size"),
            mean_iterations=("iterations", "mean"),
            median_iterations=("iterations", "median"),
            max_iterations=("iterations", "max"),
            mean_function_calls=("function_calls", "mean"),
            mean_warnflag=("optimizer_warnflag", "mean"),
        )
        .reset_index()
    )

    # Flag variance components close to zero.
    successful["block_near_zero"] = (
        successful["block_variance"].abs() < 1e-6
    )

    successful["tray_near_zero"] = (
        successful["tray_variance"].abs() < 1e-6
    )

    boundary_summary = (
        successful.groupby(
            ["true_effect", "converged"]
        )
        .agg(
            n=("fit_success", "size"),
            block_near_zero_rate=("block_near_zero", "mean"),
            tray_near_zero_rate=("tray_near_zero", "mean"),
        )
        .reset_index()
    )

    return (
        pd.DataFrame(convergence_rows),
        variance_summary,
        warning_rows,
        optimizer_rows,
        boundary_summary,
    )


def main():
    args = parse_args()

    if args.replicates < 2:
        raise ValueError("Use at least two replicates.")

    if not 0 <= args.growth_missing_rate < 1:
        raise ValueError("Missing rate must be in [0, 1).")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    allocation, registry = mc.load_design(
        args.input_dir
    )

    print("=" * 78)
    print("INSTRUMENTED MIXED-MODEL DIAGNOSTIC")
    print("=" * 78)
    print(f"Replicates per effect: {args.replicates}")
    print(f"Effects: {args.effects}")
    print(f"Seed: {args.seed}")
    print(f"Missingness: {args.growth_missing_rate}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Max iterations: {args.maxiter}")
    print(f"Trays: {len(allocation)}")
    print(f"Seedlings: {len(registry)}")
    print("=" * 78)

    records = []

    for effect_index, effect in enumerate(args.effects):
        for replicate in range(args.replicates):

            simulation_seed = (
                args.seed
                + effect_index * 10_000_000
                + replicate
            )

            data = mc.simulate_one(
                allocation,
                registry,
                effect,
                simulation_seed,
                args.growth_missing_rate
            )

            try:
                result = diagnostic_fit(
                    data,
                    args.optimizer,
                    args.maxiter
                )
            except Exception as exc:
                result = {
                    "fit_success": False,
                    "converged": False,
                    "exception": (
                        f"{type(exc).__name__}: {exc}"
                    ),
                    "optimizer": args.optimizer,
                    "maxiter": args.maxiter,
                    "n": 0,
                    "n_endpoint": len(data),
                    "warning_count": 0,
                    "warning_categories": "",
                    "warning_messages": "",
                }

            records.append({
                "true_effect": effect,
                "replicate": replicate,
                "seed": simulation_seed,
                **result
            })

            if (replicate + 1) % 10 == 0:
                print(
                    f"Effect {effect:.2f} mm: "
                    f"{replicate + 1}/{args.replicates} complete"
                )

    raw = pd.DataFrame(records)

    summaries = build_summaries(raw)

    names = [
        "convergence_rates.csv",
        "variance_component_summary.csv",
        "warning_summary.csv",
        "optimizer_summary.csv",
        "boundary_summary.csv",
    ]

    raw.to_csv(output / "diagnostic_raw_results.csv", index=False)

    for name, table in zip(names, summaries):
        table.to_csv(output / name, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\nCONVERGENCE")
    print(summaries[0].round(4).to_string(index=False))

    print("\nVARIANCE COMPONENTS")
    print(summaries[1].round(5).to_string(index=False))

    print("\nWARNING SUMMARY")
    print(summaries[2].head(30).to_string(index=False))

    print("\nOPTIMIZER SUMMARY")
    print(summaries[3].round(3).to_string(index=False))

    print("\nNEAR-ZERO VARIANCE COMPONENTS")
    print(summaries[4].round(4).to_string(index=False))

    print("\nOUTPUT DIRECTORY")
    print(output.resolve())

    print("\nNOTE")
    print(
        "A near-zero variance component is a diagnostic flag, "
        "not by itself proof of a defective model."
    )
    print(
        "Optimizer warnings, convergence status, and variance "
        "estimates must be interpreted together."
    )


if __name__ == "__main__":
    main()
