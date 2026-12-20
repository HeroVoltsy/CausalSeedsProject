#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inference calibration using existing Monte Carlo estimates.

No simulations are rerun. This script recalculates p-values and
confidence intervals from stored estimates and standard errors.

Important:
- Mixed-model t references are sensitivity analyses, not validated
  Satterthwaite/Kenward-Roger degrees of freedom.
- Block-fixed t(31) reproduces the existing cluster-robust inference
  when there are 32 tray clusters.
- t(22) is an additional residual-df sensitivity reference.
- Summaries are conditional on successful, converged fits.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t


INPUT = Path(
    "seedling_simulated_outputs/monte_carlo_t_inference/"
    "monte_carlo_raw_results.csv"
)

OUTPUT_DIR = Path(
    "seedling_simulated_outputs/inference_calibration"
)

ALPHA = 0.05


def load_results():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input: {INPUT}")

    df = pd.read_csv(INPUT)

    required = {
        "true_effect", "replicate", "method", "estimate", "se",
        "fit_success", "converged", "lower", "upper", "p"
    }

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["fit_success"] = (
        df["fit_success"].astype(str).str.lower().eq("true")
    )
    df["converged"] = (
        df["converged"].astype(str).str.lower().eq("true")
    )

    df["estimate"] = pd.to_numeric(df["estimate"], errors="coerce")
    df["se"] = pd.to_numeric(df["se"], errors="coerce")

    return df


def inference_specs():
    return {
        "mixed": [
            ("normal", None),
            ("t_df7_sensitivity", 7),
            ("t_df31_sensitivity", 31),
        ],
        "block_fixed": [
            ("normal_sensitivity", None),
            ("t_df22_sensitivity", 22),
            ("t_df31_existing", 31),
        ],
    }


def calculate_inference(estimate, se, reference, df):
    statistic = estimate / se

    if reference.startswith("normal"):
        p_value = 2 * norm.sf(abs(statistic))
        critical = norm.ppf(1 - ALPHA / 2)
    else:
        p_value = 2 * t.sf(abs(statistic), df=df)
        critical = t.ppf(1 - ALPHA / 2, df=df)

    lower = estimate - critical * se
    upper = estimate + critical * se

    return p_value, lower, upper


def calibration_table(raw):
    rows = []

    specs = inference_specs()

    for method, configurations in specs.items():
        method_data = raw.loc[
            (raw["method"] == method)
            & raw["fit_success"]
            & raw["converged"]
        ].copy()

        method_data = method_data.loc[
            method_data["estimate"].notna()
            & method_data["se"].notna()
            & (method_data["se"] > 0)
        ]

        for reference, degrees_freedom in configurations:
            for effect, group in method_data.groupby("true_effect"):

                estimates = group["estimate"].to_numpy(dtype=float)
                standard_errors = group["se"].to_numpy(dtype=float)

                inference = [
                    calculate_inference(
                        estimate,
                        standard_error,
                        reference,
                        degrees_freedom,
                    )
                    for estimate, standard_error
                    in zip(estimates, standard_errors)
                ]

                p_values = np.array([x[0] for x in inference])
                lower = np.array([x[1] for x in inference])
                upper = np.array([x[2] for x in inference])

                covered = (
                    (lower <= effect) & (effect <= upper)
                )
                rejected = p_values < ALPHA

                n = len(group)
                rejection_rate = rejected.mean()
                coverage = covered.mean()

                rows.append({
                    "method": method,
                    "inference": reference,
                    "reference_df": (
                        "normal" if degrees_freedom is None
                        else degrees_freedom
                    ),
                    "true_effect_mm": effect,
                    "n_converged": n,
                    "mean_estimate_mm": estimates.mean(),
                    "bias_mm": estimates.mean() - effect,
                    "empirical_sd_mm": estimates.std(ddof=1),
                    "mean_se_mm": standard_errors.mean(),
                    "se_to_sd_ratio": (
                        standard_errors.mean()
                        / estimates.std(ddof=1)
                    ),
                    "rejection_rate": rejection_rate,
                    "rejection_mcse": np.sqrt(
                        rejection_rate * (1 - rejection_rate) / n
                    ),
                    "ci_coverage": coverage,
                    "coverage_mcse": np.sqrt(
                        coverage * (1 - coverage) / n
                    ),
                    "mean_ci_width_mm": (upper - lower).mean(),
                })

    return pd.DataFrame(rows)


def compare_stored_inference(raw):
    """
    Check whether the original stored inference matches:
      mixed      -> normal reference
      block_fixed -> t(31) reference
    """
    rows = []

    for method, reference, df in [
        ("mixed", "normal", None),
        ("block_fixed", "t_df31_existing", 31),
    ]:
        group = raw.loc[
            (raw["method"] == method)
            & raw["fit_success"]
            & raw["converged"]
        ].copy()

        group = group.loc[
            group["estimate"].notna()
            & group["se"].notna()
            & (group["se"] > 0)
            & group["lower"].notna()
            & group["upper"].notna()
            & group["p"].notna()
        ]

        recalculated = [
            calculate_inference(
                row.estimate, row.se,
                "normal" if df is None else "t",
                df,
            )
            for row in group.itertuples()
        ]

        p_new = np.array([x[0] for x in recalculated])
        lower_new = np.array([x[1] for x in recalculated])
        upper_new = np.array([x[2] for x in recalculated])

        rows.append({
            "method": method,
            "expected_reference": reference,
            "n_checked": len(group),
            "max_abs_p_difference": np.max(
                np.abs(p_new - group["p"].to_numpy())
            ),
            "max_abs_lower_difference": np.max(
                np.abs(lower_new - group["lower"].to_numpy())
            ),
            "max_abs_upper_difference": np.max(
                np.abs(upper_new - group["upper"].to_numpy())
            ),
        })

    return pd.DataFrame(rows)


def convergence_table(raw):
    rows = []

    for method, group in raw.groupby("method"):
        for effect, subset in group.groupby("true_effect"):
            successful = subset["fit_success"]
            converged = subset["converged"]

            rows.append({
                "method": method,
                "true_effect_mm": effect,
                "total_replicates": len(subset),
                "fit_successes": int(successful.sum()),
                "converged_fits": int(
                    (successful & converged).sum()
                ),
                "fit_success_rate": successful.mean(),
                "convergence_rate": (
                    successful & converged
                ).mean(),
            })

    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_results()

    calibration = calibration_table(raw)
    checks = compare_stored_inference(raw)
    convergence = convergence_table(raw)

    calibration_path = (
        OUTPUT_DIR / "inference_calibration_summary.csv"
    )
    checks_path = (
        OUTPUT_DIR / "stored_inference_checks.csv"
    )
    convergence_path = (
        OUTPUT_DIR / "convergence_summary.csv"
    )

    calibration.to_csv(calibration_path, index=False)
    checks.to_csv(checks_path, index=False)
    convergence.to_csv(convergence_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\n" + "=" * 90)
    print("INFERENCE CALIBRATION")
    print("=" * 90)
    print(
        "Only successful, converged fits are included in "
        "the calibration summaries."
    )

    print("\nCALIBRATION RESULTS")
    print(
        calibration.round(4).to_string(index=False)
    )

    print("\nCHECK AGAINST STORED INFERENCE")
    print(
        checks.to_string(index=False)
    )

    print("\nCONVERGENCE")
    print(
        convergence.round(4).to_string(index=False)
    )

    print("\nOUTPUTS")
    print(calibration_path)
    print(checks_path)
    print(convergence_path)

    print("\nINTERPRETATION NOTES")
    print("- Null-effect rejection rate should be near 0.05.")
    print("- 95% CI coverage should be near 0.95.")
    print("- MCSE quantifies Monte Carlo uncertainty.")
    print("- Alternative degrees of freedom are sensitivity checks.")
    print("- Calibration is conditional on model convergence.")


if __name__ == "__main__":
    main()
