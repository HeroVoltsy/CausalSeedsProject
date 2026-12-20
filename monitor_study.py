#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
21-Day Seedling Experiment Monitor

Modes:
    preparation: Check file/template readiness. No overdue classifications.
    active:      Monitor measurements due up to the supplied/current date.
    completed:   Audit the full study after Day 21 has elapsed.

Study schedule:
    Days 0-21 inclusive
    PPFD: 09:00, 12:00, 15:00 on selected environmental days
    Soil moisture: daily at 09:00
    Soil temperature: 12:00 on selected environmental days
    Logger: every 15 minutes from actual installation time
"""

import argparse
from pathlib import Path
from datetime import datetime, date, timedelta

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

STUDY_DAYS = list(range(22))

ENVIRONMENT_DAYS = [0, 3, 7, 10, 14, 17, 21]

TIMEPOINTS = ["09:00", "12:00", "15:00"]

SOIL_MOISTURE_TIME = "09:00"
SOIL_TEMPERATURE_TIME = "12:00"

LOGGER_INTERVAL_MINUTES = 15

VALID_TREATMENTS = {"Water", "Additive"}


# ============================================================
# FILE SCHEMAS
# ============================================================

REQUIRED_FILES = {
    "allocation.csv": None,
    "seedling_registry.csv": None,
    "growth_measurements_template.csv": [
        "seedling_id",
        "block_id",
        "tray_id",
        "treatment",
        "day",
        "measurement_date",
        "height_mm",
        "missing_reason",
    ],
    "environment_manual_template.csv": [
        "block_id",
        "tray_id",
        "day",
        "timepoint",
        "ppfd_umol_m2_s",
        "soil_moisture",
        "soil_temperature_c",
    ],
    "logger_data_template.csv": [
        "block_id",
        "timestamp",
        "temperature_c",
        "relative_humidity_pct",
        "logger_id",
    ],
    "event_log_template.csv": [
        "event_id",
        "date",
        "day",
        "block_id",
        "tray_id",
        "seedling_id",
        "event_type",
        "description",
        "operator",
    ],
}


# ============================================================
# UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def load_csv(path, required_columns=None):

    if not path.exists():
        return None, [f"File not found: {path.name}"]

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, [f"Could not read {path.name}: {exc}"]

    if required_columns:

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            return None, [
                f"{path.name}: missing columns {missing}"
            ]

    return df, []


def clean_string(series):

    return (
        series.fillna("")
        .astype(str)
        .str.strip()
    )


def parse_date(value):

    return datetime.strptime(
        value,
        "%Y-%m-%d"
    ).date()


def parse_datetime(value):

    return datetime.fromisoformat(value)


def get_output_dir(data_dir):

    output_dir = (
        data_dir.parent / "seedling_study_outputs"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return output_dir


def get_due_days(start_date, as_of):

    return [
        day
        for day in STUDY_DAYS
        if start_date + timedelta(days=day) <= as_of.date()
    ]


def normalize_day_column(df):

    df = df.copy()

    df["day"] = pd.to_numeric(
        df["day"],
        errors="coerce"
    )

    return df


# ============================================================
# 0. PREPARATION AUDIT
# ============================================================

def preparation_audit(data_dir):

    print_section("0. PREPARATION READINESS AUDIT")

    all_ok = True

    for filename, required_columns in REQUIRED_FILES.items():

        path = data_dir / filename

        df, errors = load_csv(
            path,
            required_columns
        )

        if errors:

            all_ok = False

            for error in errors:
                print("[ERROR]", error)

            continue

        print(
            f"[PASS] {filename}: "
            f"{len(df)} rows, {len(df.columns)} columns"
        )

        if df.empty:
            print(
                f"[WARNING] {filename} contains no rows."
            )

    # Additional growth template checks.
    growth_path = (
        data_dir / "growth_measurements_template.csv"
    )

    growth, errors = load_csv(
        growth_path,
        REQUIRED_FILES["growth_measurements_template.csv"]
    )

    if not errors:

        growth = normalize_day_column(growth)

        print("\nGrowth template checks:")

        print(
            "  Unique seedling IDs:",
            growth["seedling_id"].nunique()
        )

        print(
            "  Measurement rows:",
            len(growth)
        )

        invalid_days = (
            growth["day"].isna()
            | ~growth["day"].isin(STUDY_DAYS)
        )

        duplicate_records = growth.duplicated(
            subset=["seedling_id", "day"],
            keep=False
        )

        if invalid_days.any():
            all_ok = False
            print(
                "[ERROR] Invalid study-day values:",
                invalid_days.sum()
            )
        else:
            print("[PASS] Study-day values are valid.")

        if duplicate_records.any():
            all_ok = False
            print(
                "[ERROR] Duplicate seedling/day records:",
                duplicate_records.sum()
            )
        else:
            print("[PASS] No duplicate seedling/day records.")

        invalid_treatments = (
            ~clean_string(growth["treatment"])
            .isin(VALID_TREATMENTS)
        )

        if invalid_treatments.any():
            all_ok = False
            print(
                "[ERROR] Invalid treatment labels:",
                invalid_treatments.sum()
            )
        else:
            print("[PASS] Treatment labels are valid.")

    # Additional environmental template checks.
    env_path = (
        data_dir / "environment_manual_template.csv"
    )

    env, errors = load_csv(
        env_path,
        REQUIRED_FILES["environment_manual_template.csv"]
    )

    if not errors:

        env = normalize_day_column(env)

        invalid_days = (
            env["day"].isna()
            | ~env["day"].isin(STUDY_DAYS)
        )

        if invalid_days.any():
            all_ok = False
            print(
                "[ERROR] Invalid environmental study days:",
                invalid_days.sum()
            )
        else:
            print(
                "[PASS] Environmental study-day values are valid."
            )

    print("\nPreparation audit result:")

    if all_ok:
        print(
            "[PASS] Required files and basic template checks passed."
        )
    else:
        print(
            "[WARNING] Resolve the errors above before starting."
        )

    print(
        "\nNote: This audit checks file/template readiness. "
        "It does not verify equipment calibration, treatment "
        "formulation, or actual experimental readiness."
    )


# ============================================================
# 1. DAILY GROWTH MONITORING
# ============================================================

def monitor_growth(data_dir, start_date, as_of):

    print_section("1. DAILY GROWTH MONITORING")

    path = (
        data_dir / "growth_measurements_template.csv"
    )

    required = REQUIRED_FILES[
        "growth_measurements_template.csv"
    ]

    df, errors = load_csv(path, required)

    if errors:
        for error in errors:
            print("[ERROR]", error)
        return

    df = normalize_day_column(df)

    df["height_mm"] = pd.to_numeric(
        df["height_mm"],
        errors="coerce"
    )

    df["measurement_date"] = clean_string(
        df["measurement_date"]
    )

    df["missing_reason"] = clean_string(
        df["missing_reason"]
    )

    due_days = get_due_days(
        start_date,
        as_of
    )

    due = df[
        df["day"].isin(due_days)
    ].copy()

    recorded = due["height_mm"].notna()

    recorded_without_date = (
        recorded
        & (due["measurement_date"] == "")
    )

    missing_height = ~recorded

    documented_missing = (
        missing_height
        & (due["measurement_date"] != "")
        & (due["missing_reason"] != "")
    )

    missing_reason_absent = (
        missing_height
        & (due["measurement_date"] != "")
        & (due["missing_reason"] == "")
    )

    not_yet_recorded = (
        missing_height
        & (due["measurement_date"] == "")
    )

    print(f"Study start: {start_date}")
    print(f"Monitoring date: {as_of}")
    print(f"Days currently due: {due_days}")

    print(f"\nDue measurement records: {len(due)}")
    print(f"Recorded heights: {recorded.sum()}")
    print(
        "Documented missing observations:",
        documented_missing.sum()
    )
    print(
        "Missing observations without reason:",
        missing_reason_absent.sum()
    )
    print(
        "Due but not yet recorded:",
        not_yet_recorded.sum()
    )
    print(
        "Recorded heights without measurement dates:",
        recorded_without_date.sum()
    )

    if not_yet_recorded.any():

        print("\n[OUTSTANDING] Unrecorded measurements:")

        print(
            due.loc[
                not_yet_recorded,
                ["seedling_id", "tray_id", "day"]
            ].head(15).to_string(index=False)
        )

    if documented_missing.any():

        print("\n[DOCUMENTED MISSING] Examples:")

        print(
            due.loc[
                documented_missing,
                [
                    "seedling_id",
                    "tray_id",
                    "day",
                    "missing_reason"
                ]
            ].head(15).to_string(index=False)
        )

    if missing_reason_absent.any():

        print(
            "\n[WARNING] Missing measurements have a date "
            "but no missing reason."
        )

        print(
            due.loc[
                missing_reason_absent,
                ["seedling_id", "tray_id", "day"]
            ].head(15).to_string(index=False)
        )

    if recorded_without_date.any():

        print(
            "\n[WARNING] Recorded heights have no "
            "measurement date."
        )

        print(
            due.loc[
                recorded_without_date,
                ["seedling_id", "tray_id", "day"]
            ].head(15).to_string(index=False)
        )

    future = df[
        ~df["day"].isin(due_days)
    ]

    print(
        "\nFuture/uncollected measurement records:",
        len(future)
    )

    # Save records requiring follow-up.
    outstanding = due[
        missing_height | recorded_without_date
    ].copy()

    output_dir = get_output_dir(data_dir)

    outstanding.to_csv(
        output_dir / "growth_outstanding.csv",
        index=False
    )

    print(
        "\n[OUTPUT] growth_outstanding.csv"
    )


# ============================================================
# 2. ENVIRONMENTAL MONITORING
# ============================================================

def monitor_environment(data_dir, start_date, as_of):

    print_section("2. ENVIRONMENTAL MONITORING")

    path = (
        data_dir / "environment_manual_template.csv"
    )

    required = REQUIRED_FILES[
        "environment_manual_template.csv"
    ]

    df, errors = load_csv(path, required)

    if errors:
        for error in errors:
            print("[ERROR]", error)
        return

    df = normalize_day_column(df)

    for col in [
        "ppfd_umol_m2_s",
        "soil_moisture",
        "soil_temperature_c"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["timepoint"] = clean_string(
        df["timepoint"]
    )

    due_days = get_due_days(
        start_date,
        as_of
    )

    environmental_days_due = [
        day
        for day in ENVIRONMENT_DAYS
        if day in due_days
    ]

    # PPFD: all trays, three timepoints, selected days.
    ppfd_expected = df[
        df["day"].isin(environmental_days_due)
        & df["timepoint"].isin(TIMEPOINTS)
    ].copy()

    ppfd_missing = ppfd_expected[
        ppfd_expected["ppfd_umol_m2_s"].isna()
    ]

    # Soil moisture: daily at 09:00.
    moisture_expected = df[
        df["day"].isin(due_days)
        & (df["timepoint"] == SOIL_MOISTURE_TIME)
    ].copy()

    moisture_missing = moisture_expected[
        moisture_expected["soil_moisture"].isna()
    ]

    # Soil temperature: selected days at 12:00.
    temp_expected = df[
        df["day"].isin(environmental_days_due)
        & (df["timepoint"] == SOIL_TEMPERATURE_TIME)
    ].copy()

    temp_missing = temp_expected[
        temp_expected["soil_temperature_c"].isna()
    ]

    print(f"Due study days: {due_days}")

    print("\nPPFD")
    print(f"Expected readings: {len(ppfd_expected)}")
    print(f"Missing readings: {len(ppfd_missing)}")

    print("\nSoil moisture")
    print(f"Expected readings: {len(moisture_expected)}")
    print(f"Missing readings: {len(moisture_missing)}")

    print("\nSoil temperature")
    print(f"Expected readings: {len(temp_expected)}")
    print(f"Missing readings: {len(temp_missing)}")

    for name, missing in [
        ("PPFD", ppfd_missing),
        ("Soil moisture", moisture_missing),
        ("Soil temperature", temp_missing),
    ]:

        if not missing.empty:

            print(
                f"\n[OUTSTANDING] {name} examples:"
            )

            print(
                missing[
                    [
                        "block_id",
                        "tray_id",
                        "day",
                        "timepoint",
                    ]
                ].head(10).to_string(index=False)
            )

    outstanding = pd.concat(
        [
            ppfd_missing.assign(
                measurement_type="PPFD"
            ),
            moisture_missing.assign(
                measurement_type="Soil moisture"
            ),
            temp_missing.assign(
                measurement_type="Soil temperature"
            ),
        ],
        ignore_index=True
    )

    output_dir = get_output_dir(data_dir)

    outstanding.to_csv(
        output_dir / "environment_outstanding.csv",
        index=False
    )

    print(
        "\n[OUTPUT] environment_outstanding.csv"
    )


# ============================================================
# 3. TEMPERATURE AND HUMIDITY LOGGER MONITORING
# ============================================================

def monitor_logger(
    data_dir,
    logger_start=None,
    as_of=None
):

    print_section("3. TEMPERATURE / HUMIDITY LOGGER")

    path = (
        data_dir / "logger_data_template.csv"
    )

    required = REQUIRED_FILES[
        "logger_data_template.csv"
    ]

    df, errors = load_csv(path, required)

    if errors:
        for error in errors:
            print("[ERROR]", error)
        return

    df["timestamp"] = clean_string(
        df["timestamp"]
    )

    df["timestamp_parsed"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df["temperature_c"] = pd.to_numeric(
        df["temperature_c"],
        errors="coerce"
    )

    df["relative_humidity_pct"] = pd.to_numeric(
        df["relative_humidity_pct"],
        errors="coerce"
    )

    df["block_id"] = clean_string(
        df["block_id"]
    )

    invalid_timestamp = (
        (df["timestamp"] != "")
        & df["timestamp_parsed"].isna()
    )

    invalid_rh = (
        df["relative_humidity_pct"].notna()
        & ~df["relative_humidity_pct"].between(0, 100)
    )

    print(f"Logger rows: {len(df)}")

    print(
        "Missing temperature values:",
        df["temperature_c"].isna().sum()
    )

    print(
        "Missing humidity values:",
        df["relative_humidity_pct"].isna().sum()
    )

    print(
        "Invalid timestamps:",
        invalid_timestamp.sum()
    )

    print(
        "Invalid RH values:",
        invalid_rh.sum()
    )

    if logger_start is None:

        print(
            "\n[INFO] Timestamp gap analysis skipped."
        )

        print(
            "Provide --logger-start with the actual "
            "logger installation timestamp to check "
            "15-minute recording gaps."
        )

        return

    if as_of is None:
        print("[ERROR] Monitoring time was not provided.")
        return

    if logger_start > as_of:

        print(
            "[ERROR] Logger installation time is after "
            "the monitoring time."
        )

        return

    expected_times = pd.date_range(
        start=logger_start,
        end=as_of,
        freq=f"{LOGGER_INTERVAL_MINUTES}min"
    )

    blocks = sorted(
        df.loc[
            df["block_id"] != "",
            "block_id"
        ].unique()
    )

    if not blocks:

        print(
            "[WARNING] No block IDs found in logger data."
        )

        return

    gap_records = []

    print(
        "\nLogger interval:",
        f"{LOGGER_INTERVAL_MINUTES} minutes"
    )

    print(
        "Expected timestamp range:",
        f"{logger_start} to {as_of}"
    )

    for block in blocks:

        observed = df.loc[
            (df["block_id"] == block)
            & df["timestamp_parsed"].notna(),
            "timestamp_parsed"
        ]

        observed_set = set(observed)

        missing_times = [
            timestamp
            for timestamp in expected_times
            if timestamp not in observed_set
        ]

        print(f"\nBlock {block}")

        print(
            "Expected timestamps:",
            len(expected_times)
        )

        print(
            "Observed timestamps:",
            len(observed_set)
        )

        print(
            "Missing timestamps:",
            len(missing_times)
        )

        for timestamp in missing_times:

            gap_records.append({
                "block_id": block,
                "missing_timestamp": timestamp,
            })

    output_dir = get_output_dir(data_dir)

    pd.DataFrame(
        gap_records,
        columns=[
            "block_id",
            "missing_timestamp",
        ]
    ).to_csv(
        output_dir / "logger_gaps.csv",
        index=False
    )

    print(
        "\n[OUTPUT] logger_gaps.csv"
    )


# ============================================================
# 4. EXPERIMENTAL EVENT LOG
# ============================================================

def monitor_events(data_dir):

    print_section("4. EXPERIMENTAL EVENT LOG")

    path = (
        data_dir / "event_log_template.csv"
    )

    required = REQUIRED_FILES[
        "event_log_template.csv"
    ]

    df, errors = load_csv(path, required)

    if errors:
        for error in errors:
            print("[ERROR]", error)
        return

    event_type = clean_string(
        df["event_type"]
    )

    recorded = event_type != ""

    events = df[recorded].copy()

    print(
        "Recorded events:",
        len(events)
    )

    if events.empty:

        print(
            "[INFO] No experimental events recorded yet."
        )

        return

    print("\nEvent types:")

    print(
        events["event_type"]
        .value_counts()
        .to_string()
    )

    review_terms = [
        "movement",
        "moved",
        "deviation",
        "spill",
        "missed",
        "contamination",
        "equipment",
        "failure",
    ]

    review_mask = (
        events["event_type"]
        .astype(str)
        .str.lower()
        .apply(
            lambda value: any(
                term in value
                for term in review_terms
            )
        )
    )

    review = events[review_mask]

    if not review.empty:

        print(
            "\n[REVIEW] Events requiring attention:"
        )

        print(
            review[
                [
                    "date",
                    "tray_id",
                    "event_type",
                    "description",
                ]
            ].to_string(index=False)
        )

    output_dir = get_output_dir(data_dir)

    events.to_csv(
        output_dir / "recorded_events.csv",
        index=False
    )

    print(
        "\n[OUTPUT] recorded_events.csv"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Monitor the 21-day seedling experiment."
        )
    )

    parser.add_argument(
        "--data-dir",
        default="seedling_study_data"
    )

    parser.add_argument(
        "--start-date",
        required=True,
        help="Study Day 0 date, YYYY-MM-DD"
    )

    parser.add_argument(
        "--as-of",
        default=None,
        help="Monitoring datetime, ISO format."
    )

    parser.add_argument(
        "--logger-start",
        default=None,
        help="Actual logger installation timestamp."
    )

    parser.add_argument(
        "--status",
        choices=[
            "preparation",
            "active",
            "completed",
        ],
        default="preparation"
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if not data_dir.exists():
        parser.error(
            f"Data directory does not exist: {data_dir}"
        )

    try:

        start_date = parse_date(
            args.start_date
        )

        as_of = (
            parse_datetime(args.as_of)
            if args.as_of
            else datetime.now()
        )

        logger_start = (
            parse_datetime(args.logger_start)
            if args.logger_start
            else None
        )

    except ValueError as exc:

        parser.error(
            f"Invalid date or datetime: {exc}"
        )

    # Critical fix:
    # Preparation is allowed before Day 0.
    # Active and completed modes must respect study dates.
    if (
        args.status in {"active", "completed"}
        and as_of.date() < start_date
    ):

        parser.error(
            "--as-of cannot be before --start-date "
            "in active or completed mode."
        )

    if args.status == "completed":

        completion_date = (
            start_date + timedelta(days=21)
        )

        if as_of.date() < completion_date:

            parser.error(
                "Completed status requires Day 21 "
                "to have elapsed."
            )

    print("\n21-DAY SEEDLING EXPERIMENT MONITOR")
    print("=" * 65)

    print(
        f"Study status: {args.status.upper()}"
    )

    print(
        f"Study Day 0: {start_date}"
    )

    print(
        f"Monitoring time: {as_of}"
    )

    # --------------------------------------------------------
    # PREPARATION
    # --------------------------------------------------------

    if args.status == "preparation":

        print(
            "\n[PREPARATION MODE] "
            "No observations will be classified as overdue."
        )

        preparation_audit(data_dir)

        print(
            "\n[INFO] Review allocation, templates, "
            "equipment calibration, logger installation, "
            "and treatment preparation before Day 0."
        )

        print(
            "\n[INFO] Run with --status active after "
            "the experiment has actually started."
        )

        print(
            "\nPREPARATION AUDIT COMPLETE"
        )

        return

    # --------------------------------------------------------
    # ACTIVE / COMPLETED
    # --------------------------------------------------------

    if args.status == "active":

        print(
            "\n[ACTIVE MODE] "
            "Only observations due by the monitoring "
            "date will be checked."
        )

    elif args.status == "completed":

        print(
            "\n[COMPLETION AUDIT] "
            "The study has reached Day 21. "
            "The complete schedule will be reviewed."
        )

    monitor_growth(
        data_dir,
        start_date,
        as_of
    )

    monitor_environment(
        data_dir,
        start_date,
        as_of
    )

    monitor_logger(
        data_dir,
        logger_start,
        as_of
    )

    monitor_events(data_dir)

    print("\nMONITORING COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
