# -*- coding: utf-8 -*-

#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def summarize(data_dir, outdir):

    data_dir = Path(data_dir)
    outdir = Path(outdir)

    outdir.mkdir(parents=True, exist_ok=True)

    growth_path = (
        data_dir / "growth_measurements_template.csv"
    )

    registry_path = (
        data_dir / "seedling_registry.csv"
    )

    if not growth_path.exists():
        raise FileNotFoundError(
            f"Growth data not found: {growth_path}"
        )

    if not registry_path.exists():
        raise FileNotFoundError(
            f"Seedling registry not found: {registry_path}"
        )

    # --------------------------------------------------
    # 1. Load data
    # --------------------------------------------------

    growth = pd.read_csv(growth_path)
    registry = pd.read_csv(registry_path)

    growth["day"] = pd.to_numeric(
        growth["day"],
        errors="coerce"
    )

    growth["height_mm"] = pd.to_numeric(
        growth["height_mm"],
        errors="coerce"
    )

    print("\nSEEDLING STUDY SUMMARY")
    print("=" * 60)

    print(f"Registered seedlings: {len(registry)}")
    print(f"Measurement records: {len(growth)}")

    # --------------------------------------------------
    # 2. Extract Day 0 and Day 21 measurements
    # --------------------------------------------------

    endpoint = growth[
        growth["day"].isin([0, 21])
    ].copy()

    endpoint_wide = endpoint.pivot_table(
        index="seedling_id",
        columns="day",
        values="height_mm",
        aggfunc="first"
    )

    endpoint_wide = endpoint_wide.rename(
        columns={
            0: "height_day0_mm",
            21: "height_day21_mm"
        }
    )

    # Start with registry to retain all seedlings.
    results = registry.copy()

    results = results.merge(
        endpoint_wide.reset_index(),
        on="seedling_id",
        how="left"
    )

    # Ensure both endpoint columns exist.
    for col in [
        "height_day0_mm",
        "height_day21_mm"
    ]:
        if col not in results.columns:
            results[col] = float("nan")

    # --------------------------------------------------
    # 3. Calculate endpoint growth
    # --------------------------------------------------

    results["growth_mm"] = (
        results["height_day21_mm"]
        - results["height_day0_mm"]
    )

    results["endpoint_status"] = "Complete"

    results.loc[
        results["height_day0_mm"].isna(),
        "endpoint_status"
    ] = "Missing Day 0"

    results.loc[
        results["height_day21_mm"].isna(),
        "endpoint_status"
    ] = "Missing Day 21"

    both_missing = (
        results["height_day0_mm"].isna()
        & results["height_day21_mm"].isna()
    )

    results.loc[
        both_missing,
        "endpoint_status"
    ] = "Missing Day 0 and Day 21"

    # --------------------------------------------------
    # 4. Save seedling-level endpoint results
    # --------------------------------------------------

    results.to_csv(
        outdir / "seedling_endpoint_results.csv",
        index=False
    )

    complete = results[
        results["endpoint_status"] == "Complete"
    ].copy()

    incomplete = results[
        results["endpoint_status"] != "Complete"
    ].copy()

    incomplete.to_csv(
        outdir / "incomplete_endpoint_records.csv",
        index=False
    )

    # --------------------------------------------------
    # 5. Calculate tray-level summaries
    # --------------------------------------------------

    tray_summary = (
        results.groupby(
            ["block_id", "tray_id", "treatment"],
            as_index=False
        )
        .agg(
            n_registered=("seedling_id", "count"),
            n_complete=("growth_mm", "count"),
            mean_growth_mm=("growth_mm", "mean"),
            sd_growth_mm=("growth_mm", "std"),
            mean_baseline_mm=("height_day0_mm", "mean"),
            mean_day21_mm=("height_day21_mm", "mean")
        )
    )

    tray_summary.to_csv(
        outdir / "tray_level_summary.csv",
        index=False
    )

    # --------------------------------------------------
    # 6. Treatment-level descriptive summaries
    # --------------------------------------------------

    treatment_summary = (
        tray_summary.groupby("treatment")
        .agg(
            n_trays=("tray_id", "count"),
            mean_tray_growth=("mean_growth_mm", "mean"),
            sd_tray_growth=("mean_growth_mm", "std")
        )
        .reset_index()
    )

    treatment_summary.to_csv(
        outdir / "treatment_descriptive_summary.csv",
        index=False
    )

    # --------------------------------------------------
    # 7. Report
    # --------------------------------------------------

    print("\nENDPOINT COMPLETENESS")
    print("-" * 60)

    print(f"Complete endpoints: {len(complete)}")
    print(f"Incomplete endpoints: {len(incomplete)}")

    print(
        "Missing Day 0:",
        results["height_day0_mm"].isna().sum()
    )

    print(
        "Missing Day 21:",
        results["height_day21_mm"].isna().sum()
    )

    print("\nENDPOINT STATUS")
    print(
        results["endpoint_status"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------
    # 8. Only report statistics when data exist
    # --------------------------------------------------

    if complete.empty:

        print("\n[INFO] No complete Day 0–Day 21 endpoints.")
        print(
            "[INFO] Growth statistics cannot yet be "
            "calculated."
        )

        print(
            "[INFO] This is expected when using an "
            "unfilled collection template."
        )

    else:

        print("\nSEEDLING-LEVEL GROWTH")
        print("-" * 60)

        print(
            complete["growth_mm"].describe().to_string()
        )

        print("\nTRAY-LEVEL SUMMARY")
        print("-" * 60)

        print(
            tray_summary.to_string(index=False)
        )

        print("\nTREATMENT-LEVEL DESCRIPTIVE SUMMARY")
        print("-" * 60)

        print(
            treatment_summary.to_string(index=False)
        )

    # --------------------------------------------------
    # 9. Final output
    # --------------------------------------------------

    print("\nOUTPUT FILES")
    print("-" * 60)

    for filename in [
        "seedling_endpoint_results.csv",
        "incomplete_endpoint_records.csv",
        "tray_level_summary.csv",
        "treatment_descriptive_summary.csv"
    ]:
        print(f"  {outdir / filename}")

    print("\nIMPORTANT ANALYTICAL NOTE")
    print(
        "Treatment was randomized at the tray level. "
        "The primary treatment analysis must use trays "
        "as experimental units and account for blocks."
    )

    print("\nSummary completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Summarize the 21-day seedling experiment."
    )

    parser.add_argument(
        "--data-dir",
        default="seedling_study_data"
    )

    parser.add_argument(
        "--outdir",
        default="seedling_study_outputs"
    )

    args = parser.parse_args()

    summarize(
        args.data_dir,
        args.outdir
    )
