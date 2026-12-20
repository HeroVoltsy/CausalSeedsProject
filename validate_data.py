
#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def validate_growth(data_dir):
    data_dir = Path(data_dir)

    growth_path = data_dir / "growth_measurements_template.csv"
    allocation_path = data_dir / "allocation.csv"
    registry_path = data_dir / "seedling_registry.csv"

    errors = []
    warnings = []
    information = []

    # --------------------------------------------------
    # 1. Check required files
    # --------------------------------------------------

    if not growth_path.exists():
        return [
            f"Growth measurement file not found: {growth_path}"
        ], warnings, information

    if not allocation_path.exists():
        errors.append(
            f"Allocation file not found: {allocation_path}"
        )

    if not registry_path.exists():
        errors.append(
            f"Seedling registry file not found: {registry_path}"
        )

    # --------------------------------------------------
    # 2. Load growth measurements
    # --------------------------------------------------

    df = pd.read_csv(growth_path)

    required_columns = [
        "seedling_id",
        "block_id",
        "tray_id",
        "treatment",
        "position",
        "day",
        "measurement_date",
        "height_mm",
        "health_status",
        "missing_reason",
        "operator"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing required columns: {missing_columns}"
        )
        return errors, warnings, information

    # --------------------------------------------------
    # 3. Validate identifiers and treatment labels
    # --------------------------------------------------

    if df["seedling_id"].isna().any():
        errors.append("Missing seedling IDs detected.")

    if df["block_id"].isna().any():
        errors.append("Missing block IDs detected.")

    if df["tray_id"].isna().any():
        errors.append("Missing tray IDs detected.")

    valid_treatments = {"Water", "Additive"}

    invalid_treatments = (
        df["treatment"].notna()
        & ~df["treatment"].isin(valid_treatments)
    )

    if invalid_treatments.any():
        errors.append(
            f"{invalid_treatments.sum()} invalid treatment labels."
        )

    # --------------------------------------------------
    # 4. Validate measurement days
    # --------------------------------------------------

    df["day"] = pd.to_numeric(
        df["day"],
        errors="coerce"
    )

    if df["day"].isna().any():
        errors.append("Missing or invalid day values.")

    else:
        invalid_days = ~df["day"].between(0, 21)

        if invalid_days.any():
            errors.append(
                f"{invalid_days.sum()} day values "
                "outside the range 0-21."
            )

        non_integer_days = df["day"] % 1 != 0

        if non_integer_days.any():
            errors.append("Non-integer day values detected.")

    # --------------------------------------------------
    # 5. Detect duplicate seedling/day records
    # --------------------------------------------------

    duplicates = df.duplicated(
        subset=["seedling_id", "day"],
        keep=False
    )

    if duplicates.any():
        errors.append(
            f"{duplicates.sum()} duplicate seedling/day records."
        )

    # --------------------------------------------------
    # 6. Validate height values
    # --------------------------------------------------

    df["height_mm"] = pd.to_numeric(
        df["height_mm"],
        errors="coerce"
    )

    original_height = pd.read_csv(
        growth_path
    )["height_mm"]

    invalid_numeric = (
        original_height.notna()
        & df["height_mm"].isna()
    )

    if invalid_numeric.any():
        errors.append(
            f"{invalid_numeric.sum()} non-numeric height values."
        )

    invalid_height = (
        df["height_mm"].notna()
        & (df["height_mm"] <= 0)
    )

    if invalid_height.any():
        errors.append(
            f"{invalid_height.sum()} non-positive height values."
        )

    # --------------------------------------------------
    # 7. Distinguish uncollected from missing measurements
    # --------------------------------------------------

    measurement_date = (
        df["measurement_date"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    missing_reason = (
        df["missing_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    has_measurement_date = measurement_date != ""
    has_missing_reason = missing_reason != ""

    missing_height = df["height_mm"].isna()

    # A blank height with no measurement date is an
    # uncollected template row, not a missing observation.
    uncollected = (
        missing_height
        & ~has_measurement_date
    )

    # A scheduled measurement has a date but no height.
    scheduled_missing = (
        missing_height
        & has_measurement_date
    )

    unexplained_missing = (
        scheduled_missing
        & ~has_missing_reason
    )

    explained_missing = (
        scheduled_missing
        & has_missing_reason
    )

    if uncollected.any():
        information.append(
            f"{uncollected.sum()} measurements "
            "have not yet been collected."
        )

    if explained_missing.any():
        warnings.append(
            f"{explained_missing.sum()} scheduled measurements "
            "are missing, with reasons recorded."
        )

    if unexplained_missing.any():
        warnings.append(
            f"{unexplained_missing.sum()} scheduled measurements "
            "are missing without a recorded reason."
        )

    # A recorded height should have a measurement date.
    recorded_without_date = (
        df["height_mm"].notna()
        & ~has_measurement_date
    )

    if recorded_without_date.any():
        warnings.append(
            f"{recorded_without_date.sum()} recorded heights "
            "have no measurement date."
        )

    # --------------------------------------------------
    # 8. Check completeness of seedling/day records
    # --------------------------------------------------

    expected_days = set(range(22))

    incomplete_seedlings = []

    for seedling_id, group in df.groupby(
        "seedling_id",
        dropna=True
    ):
        observed_days = set(
            group["day"].dropna().astype(int)
        )

        if observed_days != expected_days:
            incomplete_seedlings.append(seedling_id)

    if incomplete_seedlings:
        warnings.append(
            f"{len(incomplete_seedlings)} seedlings "
            "have incomplete day records."
        )

    # --------------------------------------------------
    # 9. Validate allocation
    # --------------------------------------------------

    if allocation_path.exists():

        allocation = pd.read_csv(allocation_path)

        allocation_required = [
            "block_id",
            "tray_id",
            "position",
            "treatment"
        ]

        missing_allocation_columns = [
            col for col in allocation_required
            if col not in allocation.columns
        ]

        if missing_allocation_columns:
            errors.append(
                "Allocation file missing columns: "
                f"{missing_allocation_columns}"
            )

        else:

            if allocation["tray_id"].duplicated().any():
                errors.append(
                    "Duplicate tray IDs in allocation."
                )

            if allocation["position"].isna().any():
                errors.append(
                    "Missing tray positions in allocation."
                )

            balance = allocation.groupby(
                ["block_id", "treatment"]
            ).size().unstack(fill_value=0)

            if not (
                {"Water", "Additive"}.issubset(
                    balance.columns
                )
            ):
                errors.append(
                    "One or more treatments are absent."
                )

            else:

                balanced_blocks = (
                    (balance["Water"] == 2)
                    & (balance["Additive"] == 2)
                )

                if not balanced_blocks.all():
                    errors.append(
                        "Treatment allocation is not balanced "
                        "within every block."
                    )

            if not allocation["treatment"].isin(
                valid_treatments
            ).all():
                errors.append(
                    "Invalid treatment labels in allocation."
                )

    # --------------------------------------------------
    # 10. Validate seedling registry
    # --------------------------------------------------

    if registry_path.exists():

        registry = pd.read_csv(registry_path)

        registry_required = [
            "seedling_id",
            "block_id",
            "tray_id",
            "treatment"
        ]

        missing_registry_columns = [
            col for col in registry_required
            if col not in registry.columns
        ]

        if missing_registry_columns:
            errors.append(
                "Registry file missing columns: "
                f"{missing_registry_columns}"
            )

        else:

            if registry["seedling_id"].duplicated().any():
                errors.append(
                    "Duplicate seedling IDs in registry."
                )

            registry_ids = set(
                registry["seedling_id"].dropna()
            )

            measurement_ids = set(
                df["seedling_id"].dropna()
            )

            unknown_ids = measurement_ids - registry_ids

            if unknown_ids:
                errors.append(
                    f"{len(unknown_ids)} measurement IDs "
                    "are absent from the registry."
                )

            missing_ids = registry_ids - measurement_ids

            if missing_ids:
                warnings.append(
                    f"{len(missing_ids)} registered seedlings "
                    "have no measurement records."
                )

    return errors, warnings, information


# ------------------------------------------------------
# Main
# ------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Validate the 21-day seedling study data."
    )

    parser.add_argument(
        "--data-dir",
        default="seedling_study_data",
        help="Directory containing study CSV files."
    )

    args = parser.parse_args()

    errors, warnings, information = validate_growth(
        args.data_dir
    )

    print("\nSEEDLING DATA VALIDATION REPORT")
    print("=" * 55)

    for message in information:
        print("[INFO]", message)

    for message in warnings:
        print("[WARNING]", message)

    for message in errors:
        print("[ERROR]", message)

    print("=" * 55)

    if errors:
        print("[FAIL] Validation completed with errors.")
        raise SystemExit(1)

    elif warnings:
        print("[PASS WITH WARNINGS] Review the warnings above.")

    else:
        print("[PASS] No validation issues detected.")


if __name__ == "__main__":
    main()
