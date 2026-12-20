
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Monte Carlo validation of the 21-day seedling experiment.

Reproduces the growth data-generating process in simulate_study.py,
including block/tray/individual effects, environmental effects,
daily growth noise, and missing measurements.

The environmental CSV/logger exports are omitted because they are
not required for evaluating the treatment-analysis pipeline.

Primary contrast:
    Additive - Water

Models:
    1. Mixed-effects model:
       Random intercept for block and tray variance component.

    2. Block-fixed model:
       Fixed block effects and tray-clustered standard errors,
       with small-sample degrees-of-freedom correction and t inference.

Synthetic experiments only. No biological claims are implied.
"""

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from statsmodels.tools.sm_exceptions import ConvergenceWarning


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

ALPHA = 0.05

TREATMENT_FORMULA = (
    'C(treatment, Treatment(reference="Additive"))'
)

TREATMENT_TERM = (
    'C(treatment, Treatment(reference="Additive"))[T.Water]'
)


# ---------------------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Monte Carlo validation of the seedling experiment."
    )

    parser.add_argument(
        "--input-dir",
        default="seedling_study_data"
    )

    parser.add_argument(
        "--output-dir",
        default="seedling_simulated_outputs/monte_carlo"
    )

    parser.add_argument(
        "--replicates",
        type=int,
        default=500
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

    return parser.parse_args()


# ---------------------------------------------------------------------
# DESIGN LOADING
# ---------------------------------------------------------------------

def load_design(input_dir):

    input_dir = Path(input_dir)

    allocation = pd.read_csv(
        input_dir / "allocation.csv"
    )

    registry = pd.read_csv(
        input_dir / "seedling_registry.csv"
    )

    required_allocation = {
        "tray_id",
        "block_id",
        "treatment"
    }

    required_registry = {
        "seedling_id",
        "tray_id",
        "position"
    }

    if not required_allocation.issubset(allocation.columns):
        raise ValueError(
            "Allocation file is missing required columns."
        )

    if not required_registry.issubset(registry.columns):
        raise ValueError(
            "Registry file is missing required columns."
        )

    if allocation["tray_id"].duplicated().any():
        raise ValueError("Duplicate tray IDs in allocation.")

    if registry["seedling_id"].duplicated().any():
        raise ValueError("Duplicate seedling IDs in registry.")

    if not set(registry["tray_id"]).issubset(
        set(allocation["tray_id"])
    ):
        raise ValueError("Registry contains unknown trays.")

    merged = registry.merge(
        allocation[
            ["tray_id", "block_id", "treatment"]
        ],
        on="tray_id",
        suffixes=("", "_allocation"),
        validate="many_to_one"
    )

    for column in ["block_id", "treatment"]:

        if not (
            merged[column].astype(str)
            == merged[f"{column}_allocation"].astype(str)
        ).all():

            raise ValueError(
                f"Allocation mismatch: {column}"
            )

    merged = merged[
        [
            "seedling_id",
            "block_id",
            "tray_id",
            "treatment",
            "position"
        ]
    ].copy()

    if set(allocation["treatment"].astype(str)) != {
        "Additive",
        "Water"
    }:
        raise ValueError(
            "Allocation must contain Additive and Water."
        )

    return allocation, merged


# ---------------------------------------------------------------------
# DATA GENERATING PROCESS
# ---------------------------------------------------------------------

def simulate_one(
    allocation,
    registry,
    effect_mm,
    seed,
    missing_rate
):
    """
    Simulate one experiment using the same growth DGP structure
    as simulate_study.py.

    The treatment effect is distributed across 21 growth days.
    """

    rng = np.random.default_rng(seed)

    blocks = sorted(
        allocation["block_id"].unique()
    )

    trays = allocation.set_index(
        "tray_id"
    ).to_dict("index")

    # Block-level effects.
    block_effect = {
        block: rng.normal(0, 0.025)
        for block in blocks
    }

    block_light = {
        block: rng.normal(0, 18)
        for block in blocks
    }

    block_temperature = {
        block: rng.normal(0, 0.8)
        for block in blocks
    }

    # Tray-level effects.
    tray_effect = {
        tray: rng.normal(0, 0.035)
        for tray in trays
    }

    tray_light = {
        tray: rng.normal(0, 12)
        for tray in trays
    }

    moisture = {
        tray: np.clip(
            rng.normal(0.30, 0.025),
            0.20,
            0.40
        )
        for tray in trays
    }

    # Environmental process.
    daily_environment = {}

    for day in range(22):

        for block in blocks:

            temperatures = []

            for minute in range(
                8 * 60,
                18 * 60 + 1,
                15
            ):

                hour = minute / 60

                diurnal = math.sin(
                    math.pi * (hour - 8) / 10
                )

                temperature = (
                    25.0
                    + block_temperature[block]
                    + 2.3 * diurnal
                    + rng.normal(0, 0.35)
                )

                temperatures.append(temperature)

            block_mean_temp = np.mean(
                temperatures
            )

            block_trays = allocation[
                allocation["block_id"] == block
            ]

            for _, tray in block_trays.iterrows():

                tray_id = tray["tray_id"]

                moisture[tray_id] = np.clip(
                    0.85 * moisture[tray_id]
                    + 0.15 * 0.30
                    + rng.normal(0, 0.008),
                    0.18,
                    0.43
                )

                ppfd_values = []

                for time_factor in [
                    0.78,
                    1.00,
                    0.84
                ]:

                    ppfd = (
                        260 * time_factor
                        + block_light[block]
                        + tray_light[tray_id]
                        + rng.normal(0, 12)
                    )

                    ppfd_values.append(
                        np.clip(ppfd, 60, 600)
                    )

                daily_environment[
                    (tray_id, day)
                ] = {
                    "ppfd": np.mean(ppfd_values),
                    "temperature": block_mean_temp,
                    "moisture": moisture[tray_id]
                }

    # Seedling baseline and individual growth rate.
    states = {}

    for _, row in registry.iterrows():

        baseline = np.clip(
            rng.normal(42.0, 3.5),
            32.0,
            52.0
        )

        states[row["seedling_id"]] = {
            "baseline": baseline,
            "height": baseline,
            "growth_rate": rng.normal(0.46, 0.065),
            "tray_id": row["tray_id"],
            "block_id": row["block_id"],
            "treatment": row["treatment"]
        }

    records = []

    # Daily growth process.
    for day in range(22):

        for _, row in registry.iterrows():

            seedling_id = row["seedling_id"]
            state = states[seedling_id]

            tray_id = state["tray_id"]
            block = state["block_id"]

            if day > 0:

                env = daily_environment[
                    (tray_id, day)
                ]

                light_effect = (
                    0.012
                    * (env["ppfd"] - 250)
                    / 100
                )

                temperature_effect = (
                    -0.004
                    * (env["temperature"] - 25) ** 2
                )

                moisture_effect = (
                    0.35
                    * (env["moisture"] - 0.30)
                )

                treatment_daily = (
                    effect_mm / 21.0
                    if state["treatment"] == "Additive"
                    else 0.0
                )

                daily_growth = (
                    state["growth_rate"]
                    + tray_effect[tray_id]
                    + block_effect[block]
                    + light_effect
                    + temperature_effect
                    + moisture_effect
                    + treatment_daily
                    + rng.normal(0, 0.055)
                )

                state["height"] += max(
                    0.05,
                    daily_growth
                )

            # Independent measurement missingness.
            observed = (
                rng.random() >= missing_rate
            )

            records.append({
                "seedling_id": seedling_id,
                "block_id": block,
                "tray_id": tray_id,
                "treatment": state["treatment"],
                "day": day,
                "height_day0_mm": (
                    state["baseline"]
                    if day == 0 and observed
                    else np.nan
                    if day == 0
                    else None
                ),
                "height_day21_mm": (
                    state["height"]
                    if day == 21 and observed
                    else np.nan
                    if day == 21
                    else None
                )
            })

    out = pd.DataFrame(records)

    # One endpoint record per seedling with an observed Day 21 value.
    endpoint = out[
        (out["day"] == 21)
        & out["height_day21_mm"].notna()
    ].copy()

    # Reconstruct baseline observations.
    baseline = out[
        (out["day"] == 0)
        & out["height_day0_mm"].notna()
    ][
        ["seedling_id", "height_day0_mm"]
    ]

    endpoint = endpoint.drop(
        columns=["height_day0_mm"]
    ).merge(
        baseline,
        on="seedling_id",
        how="left",
        validate="one_to_one"
    )

    endpoint = endpoint.drop(
        columns=["day"]
    )

    return endpoint


# ---------------------------------------------------------------------
# ANALYSIS DATA
# ---------------------------------------------------------------------

def prepare_analysis_data(data):
    """
    Apply one consistent complete-case rule before fitting either model.

    Both models use exactly the same seedlings.
    """

    required = [
        "height_day21_mm",
        "height_day0_mm",
        "treatment",
        "block_id",
        "tray_id"
    ]

    analysis = data.dropna(
        subset=required
    ).copy()

    analysis = analysis.reset_index(
        drop=True
    )

    if analysis.empty:
        raise ValueError(
            "No complete endpoint records available."
        )

    if analysis["treatment"].nunique() != 2:
        raise ValueError(
            "Both treatment groups are required."
        )

    if set(
        analysis["treatment"].astype(str)
    ) != {"Additive", "Water"}:

        raise ValueError(
            "Unexpected treatment labels."
        )

    analysis["treatment"] = pd.Categorical(
        analysis["treatment"],
        categories=["Additive", "Water"]
    )

    analysis["baseline_centered"] = (
        analysis["height_day0_mm"]
        - analysis["height_day0_mm"].mean()
    )

    if analysis["baseline_centered"].isna().any():
        raise ValueError(
            "Missing baseline values remain."
        )

    return analysis


# ---------------------------------------------------------------------
# CONTRAST CONVERSION
# ---------------------------------------------------------------------

def convert_contrast(
    estimate,
    lower,
    upper
):
    """
    Convert Water - Additive into Additive - Water.

    Negating a contrast reverses its confidence interval endpoints.
    """

    return {
        "estimate": -float(estimate),
        "lower": -float(upper),
        "upper": -float(lower)
    }


# ---------------------------------------------------------------------
# MODEL 1: MIXED EFFECTS
# ---------------------------------------------------------------------

def fit_mixed(data):

    analysis = prepare_analysis_data(data)

    model = smf.mixedlm(
        f"height_day21_mm ~ {TREATMENT_FORMULA} "
        "+ baseline_centered",
        data=analysis,
        groups=analysis["block_id"],
        re_formula="1",
        vc_formula={
            "tray": "0 + C(tray_id)"
        }
    )

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning
        )

        fit = model.fit(
            reml=True,
            method="lbfgs",
            maxiter=500,
            disp=False
        )

    ci = fit.conf_int().loc[
        TREATMENT_TERM
    ]

    contrast = convert_contrast(
        fit.params[TREATMENT_TERM],
        ci.iloc[0],
        ci.iloc[1]
    )

    return {
        **contrast,
        "se": float(
            fit.bse[TREATMENT_TERM]
        ),
        "p": float(
            fit.pvalues[TREATMENT_TERM]
        ),
        "fit_success": True,
        "converged": bool(fit.converged),
        "n": len(analysis),
        "n_endpoint": len(data)
    }


# ---------------------------------------------------------------------
# MODEL 2: BLOCK FIXED EFFECTS
# ---------------------------------------------------------------------

def fit_block_fixed(data):

    analysis = prepare_analysis_data(data)

    fit = smf.ols(
        f"height_day21_mm ~ {TREATMENT_FORMULA} "
        "+ baseline_centered + C(block_id)",
        data=analysis
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": analysis["tray_id"],
            "use_correction": True,
            "df_correction": True
        },
        use_t=True
    )

    ci = fit.conf_int().loc[
        TREATMENT_TERM
    ]

    contrast = convert_contrast(
        fit.params[TREATMENT_TERM],
        ci.iloc[0],
        ci.iloc[1]
    )

    return {
        **contrast,
        "se": float(
            fit.bse[TREATMENT_TERM]
        ),
        "p": float(
            fit.pvalues[TREATMENT_TERM]
        ),
        "fit_success": True,
        "converged": True,
        "n": len(analysis),
        "n_endpoint": len(data),
        "n_tray_clusters": int(
            analysis["tray_id"].nunique()
        )
    }


# ---------------------------------------------------------------------
# MONTE CARLO STANDARD ERRORS
# ---------------------------------------------------------------------

def binomial_mcse(proportion, n):

    if n <= 0 or not np.isfinite(proportion):
        return np.nan

    return math.sqrt(
        proportion * (1 - proportion) / n
    )


# ---------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------

def summarize(results, effects):

    rows = []

    for method in [
        "mixed",
        "block_fixed"
    ]:

        for effect in effects:

            sub_all = results[
                (results["method"] == method)
                & (results["true_effect"] == effect)
            ]

            fit_success = (
                sub_all["fit_success"]
                .fillna(False)
                .astype(bool)
            )

            converged_flag = (
                sub_all["converged"]
                .fillna(False)
                .astype(bool)
            )

            usable = sub_all[
                fit_success & converged_flag
            ].copy()

            total = len(sub_all)
            successful = int(fit_success.sum())
            converged = len(usable)

            row = {
                "method": method,
                "true_effect_mm": effect,
                "total_replicates": total,
                "fit_successes": successful,
                "converged_fits": converged,
                "fit_success_rate": (
                    successful / total
                    if total else np.nan
                ),
                "convergence_rate": (
                    converged / total
                    if total else np.nan
                )
            }

            if usable.empty:
                rows.append(row)
                continue

            estimates = usable[
                "estimate"
            ].to_numpy(dtype=float)

            standard_errors = usable[
                "se"
            ].to_numpy(dtype=float)

            p_values = usable[
                "p"
            ].to_numpy(dtype=float)

            covered = (
                (usable["lower"] <= effect)
                & (usable["upper"] >= effect)
            ).to_numpy()

            rejection = (
                p_values < ALPHA
            )

            mean_estimate = estimates.mean()
            bias = mean_estimate - effect

            empirical_sd = (
                estimates.std(ddof=1)
                if len(estimates) > 1
                else np.nan
            )

            coverage = covered.mean()
            rejection_rate = rejection.mean()

            row.update({

                "mean_estimate_mm": mean_estimate,

                "bias_mm": bias,

                "empirical_sd_mm": empirical_sd,

                "mean_se_mm": standard_errors.mean(),

                "se_to_empirical_sd_ratio": (
                    standard_errors.mean() / empirical_sd
                    if empirical_sd > 0
                    else np.nan
                ),

                "rejection_rate": rejection_rate,

                "rejection_mcse": binomial_mcse(
                    rejection_rate,
                    len(rejection)
                ),

                "ci_coverage": coverage,

                "coverage_mcse": binomial_mcse(
                    coverage,
                    len(covered)
                ),

                "mean_ci_width_mm": (
                    usable["upper"]
                    - usable["lower"]
                ).mean(),

                "mean_n_complete": usable["n"].mean(),

                "mean_n_endpoint": usable["n_endpoint"].mean()
            })

            if method == "block_fixed":

                row["mean_tray_clusters"] = (
                    usable["n_tray_clusters"].mean()
                )

            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    args = parse_args()

    if args.replicates < 2:
        raise ValueError(
            "Use at least two replicates."
        )

    if not 0 <= args.growth_missing_rate < 1:
        raise ValueError(
            "Missing rate must be in [0, 1)."
        )

    if not args.effects:
        raise ValueError(
            "At least one treatment effect is required."
        )

    if len(set(args.effects)) != len(args.effects):
        raise ValueError(
            "Treatment effects must be unique."
        )

    output = Path(args.output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True
    )

    allocation, registry = load_design(
        args.input_dir
    )

    print("=" * 72)
    print("MONTE CARLO VALIDATION")
    print("=" * 72)

    print(
        f"Replicates per effect: {args.replicates}"
    )

    print(
        f"Effects: {args.effects}"
    )

    print(
        f"Seed: {args.seed}"
    )

    print(
        f"Missingness: {args.growth_missing_rate}"
    )

    print(
        f"Trays: {len(allocation)}"
    )

    print(
        f"Seedlings: {len(registry)}"
    )

    print("=" * 72)

    records = []

    for effect_index, effect in enumerate(
        args.effects
    ):

        for replicate in range(
            args.replicates
        ):

            simulation_seed = (
                args.seed
                + effect_index * 10_000_000
                + replicate
            )

            data = simulate_one(
                allocation,
                registry,
                effect,
                simulation_seed,
                args.growth_missing_rate
            )

            for method, fitter in [
                ("mixed", fit_mixed),
                ("block_fixed", fit_block_fixed)
            ]:

                try:

                    fit = fitter(data)

                    records.append({
                        "true_effect": effect,
                        "replicate": replicate,
                        "seed": simulation_seed,
                        "method": method,
                        **fit,
                        "error": None
                    })

                except Exception as exc:

                    records.append({

                        "true_effect": effect,
                        "replicate": replicate,
                        "seed": simulation_seed,
                        "method": method,

                        "estimate": np.nan,
                        "se": np.nan,
                        "p": np.nan,
                        "lower": np.nan,
                        "upper": np.nan,

                        "fit_success": False,
                        "converged": False,

                        "n": 0,
                        "n_endpoint": len(data),

                        "error": str(exc)
                    })

            if (replicate + 1) % 25 == 0:

                print(
                    f"Effect {effect:.2f} mm: "
                    f"{replicate + 1}/{args.replicates} "
                    "replicates completed"
                )

    # -----------------------------------------------------------------
    # EXPORT
    # -----------------------------------------------------------------

    raw = pd.DataFrame(records)

    summary = summarize(
        raw,
        args.effects
    )

    raw_path = (
        output / "monte_carlo_raw_results.csv"
    )

    summary_path = (
        output / "monte_carlo_summary.csv"
    )

    raw.to_csv(
        raw_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # -----------------------------------------------------------------
    # REPORT
    # -----------------------------------------------------------------

    print("\nMONTE CARLO SUMMARY")

    print(
        summary.to_string(index=False)
    )

    print("\nFIT STATUS")

    status = (
        raw.groupby(
            ["method", "true_effect"]
        )
        .agg(
            attempted=("fit_success", "size"),
            successful=("fit_success", "sum"),
            converged=("converged", "sum")
        )
        .reset_index()
    )

    print(
        status.to_string(index=False)
    )

    failures = raw[
        ~raw["fit_success"].fillna(False)
    ]

    if not failures.empty:

        print("\nFIT ERRORS")

        print(
            failures[
                [
                    "method",
                    "true_effect",
                    "replicate",
                    "error"
                ]
            ].to_string(index=False)
        )

    nonconverged = raw[
        raw["fit_success"].fillna(False)
        & ~raw["converged"].fillna(False)
    ]

    if not nonconverged.empty:

        print("\nNON-CONVERGED MIXED MODEL FITS")

        print(
            nonconverged[
                [
                    "true_effect",
                    "replicate",
                    "estimate",
                    "se",
                    "p"
                ]
            ].to_string(index=False)
        )

    print("\nSAVED OUTPUTS")

    print(raw_path)
    print(summary_path)


if __name__ == "__main__":
    main()
