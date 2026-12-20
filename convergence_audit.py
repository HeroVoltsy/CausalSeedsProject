#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Audit mixed-model convergence in the existing Monte Carlo results."""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path(
    "seedling_simulated_outputs/monte_carlo_t_inference/"
    "monte_carlo_raw_results.csv"
)

OUTPUT_DIR = Path(
    "seedling_simulated_outputs/convergence_audit"
)


def as_bool(series):
    return series.astype(str).str.strip().str.lower().eq("true")


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)
    df = df.loc[df["method"] == "mixed"].copy()

    df["fit_success"] = as_bool(df["fit_success"])
    df["converged"] = as_bool(df["converged"])

    for col in ["estimate", "se", "p", "n"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["convergence_status"] = np.where(
        df["converged"], "converged", "not_converged"
    )

    # 1. Convergence rates by true effect.
    rate_rows = []

    for effect, group in df.groupby("true_effect"):
        n = len(group)
        successful = group["fit_success"]
        converged = group["converged"]

        rate_rows.append({
            "true_effect_mm": effect,
            "replicates": n,
            "fit_successes": int(successful.sum()),
            "converged": int((successful & converged).sum()),
            "nonconverged": int(
                (successful & ~converged).sum()
            ),
            "convergence_rate": (successful & converged).mean(),
        })

    rates = pd.DataFrame(rate_rows)

    # 2. Compare estimates from converged and non-converged fits.
    comparison = (
        df.loc[df["fit_success"]]
        .groupby(["true_effect", "convergence_status"])
        .agg(
            n=("estimate", "count"),
            mean_estimate=("estimate", "mean"),
            sd_estimate=("estimate", "std"),
            mean_se=("se", "mean"),
            median_se=("se", "median"),
            mean_p=("p", "mean"),
            mean_n=("n", "mean"),
        )
        .reset_index()
    )

    # 3. Inspect stored errors/warnings.
    if "error" in df.columns:
        error_values = (
            df["error"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        df["error_text"] = error_values.replace("", "<blank>")

        error_summary = (
            df.groupby(["converged", "error_text"], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
    else:
        error_summary = pd.DataFrame(
            columns=["converged", "error_text", "count"]
        )

    # 4. Identify the most extreme non-converged estimates.
    nonconverged = df.loc[
        df["fit_success"] & ~df["converged"]
    ].copy()

    nonconverged["absolute_error"] = (
        nonconverged["estimate"] - nonconverged["true_effect"]
    ).abs()

    extreme = nonconverged.sort_values(
        "absolute_error", ascending=False
    ).head(30)

    # 5. Save audit outputs.
    outputs = {
        "convergence_rates.csv": rates,
        "convergence_comparison.csv": comparison,
        "convergence_error_messages.csv": error_summary,
        "largest_nonconverged_deviations.csv": extreme,
    }

    for filename, table in outputs.items():
        table.to_csv(OUTPUT_DIR / filename, index=False)

    # 6. Console report.
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("\n" + "=" * 85)
    print("MIXED MODEL CONVERGENCE AUDIT")
    print("=" * 85)

    print("\nCONVERGENCE RATES")
    print(rates.round(4).to_string(index=False))

    print("\nCONVERGED VS NON-CONVERGED FITS")
    print(comparison.round(4).to_string(index=False))

    print("\nERROR / WARNING FIELD")
    print(error_summary.head(25).to_string(index=False))

    print("\nLARGEST NON-CONVERGED ESTIMATE DEVIATIONS")
    cols = [
        "true_effect", "replicate", "seed", "estimate",
        "se", "p", "n", "absolute_error", "error"
    ]
    cols = [c for c in cols if c in extreme.columns]
    print(extreme[cols].to_string(index=False))

    print("\nIMPORTANT")
    print(
        "The raw file may not preserve optimizer warnings or "
        "variance-component estimates."
    )
    print(
        "A blank error field does not establish that a fit "
        "was numerically well behaved."
    )

    print("\nSAVED FILES")
    for filename in outputs:
        print(OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
