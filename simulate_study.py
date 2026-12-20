#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
21-Day Seedling Experiment Simulator

Generates synthetic observations for an existing randomized block design.

Design:
    8 blocks
    32 trays
    128 seedlings
    4 seedlings per tray
    21 elapsed days (Day 0 through Day 21)

The treatment effect defaults to zero.

All generated observations are synthetic and must not be represented
as measurements from a real experiment.
"""

import argparse
import csv
import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path


FILES = {
    "allocation": "allocation.csv",
    "registry": "seedling_registry.csv",
    "growth": "growth_measurements_template.csv",
    "environment": "environment_manual_template.csv",
    "logger": "logger_data_template.csv",
    "events": "event_log_template.csv",
}


HEADERS = {
    "growth": [
        "seedling_id", "block_id", "tray_id", "treatment",
        "position", "day", "measurement_date", "height_mm",
        "health_status", "missing_reason", "operator"
    ],
    "environment": [
        "block_id", "tray_id", "day", "timepoint",
        "ppfd_umol_m2_s", "soil_moisture",
        "soil_temperature_c", "sensor_id", "operator"
    ],
    "logger": [
        "block_id", "timestamp", "temperature_c",
        "relative_humidity_pct", "logger_id"
    ],
    "events": [
        "event_id", "date", "day", "block_id", "tray_id",
        "seedling_id", "event_type", "description", "operator"
    ],
}


def write_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clamp(value, low, high):
    return max(low, min(high, value))


def rounded(value, digits=3):
    return round(float(value), digits)


def make_parser():
    parser = argparse.ArgumentParser(
        description="Simulate a complete 21-day seedling experiment."
    )

    parser.add_argument(
        "--input-dir",
        default="seedling_study_data",
        help="Directory containing allocation.csv and seedling_registry.csv"
    )

    parser.add_argument(
        "--output-dir",
        default="seedling_simulated_data",
        help="Separate directory for generated observations"
    )

    parser.add_argument(
        "--start-date",
        default="2026-12-19",
        help="Simulated Day 0 date (YYYY-MM-DD)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261220,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--treatment-effect-mm",
        type=float,
        default=0.0,
        help="Assumed total treatment effect on Day-21 growth, in mm"
    )

    parser.add_argument(
        "--growth-missing-rate",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--environment-missing-rate",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--logger-missing-rate",
        type=float,
        default=0.005
    )

    return parser


def validate_rate(name, value):
    if not 0 <= value < 1:
        raise ValueError(f"{name} must be between 0 and 1.")


def main():
    args = make_parser().parse_args()

    for name in [
        "growth_missing_rate",
        "environment_missing_rate",
        "logger_missing_rate"
    ]:
        validate_rate(name, getattr(args, name))

    start_date = date.fromisoformat(args.start_date)
    rng = random.Random(args.seed)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    allocation_path = input_dir / FILES["allocation"]
    registry_path = input_dir / FILES["registry"]

    if not allocation_path.exists() or not registry_path.exists():
        raise FileNotFoundError(
            "allocation.csv and seedling_registry.csv must exist "
            f"inside {input_dir}"
        )

    allocation = read_csv(allocation_path)
    registry = read_csv(registry_path)

    if not allocation or not registry:
        raise ValueError("Allocation and registry files cannot be empty.")

    required_allocation = {
        "block_id", "tray_id", "position", "treatment"
    }
    required_registry = {
        "seedling_id", "block_id", "tray_id", "treatment", "position"
    }

    if not required_allocation.issubset(allocation[0]):
        raise ValueError("Allocation CSV has unexpected columns.")

    if not required_registry.issubset(registry[0]):
        raise ValueError("Registry CSV has unexpected columns.")

    valid_treatments = {"Water", "Additive"}

    for row in allocation:
        if row["treatment"] not in valid_treatments:
            raise ValueError(
                f"Invalid treatment in allocation: {row['treatment']}"
            )

    trays = {}
    for row in allocation:
        tray_id = row["tray_id"]
        if tray_id in trays:
            raise ValueError(f"Duplicate tray in allocation: {tray_id}")
        trays[tray_id] = row

    seedlings_by_tray = {tray_id: [] for tray_id in trays}

    for row in registry:
        tray_id = row["tray_id"]

        if tray_id not in trays:
            raise ValueError(
                f"Registry references unknown tray: {tray_id}"
            )

        allocated = trays[tray_id]

        for field in ["block_id", "treatment", "position"]:
            if str(row[field]) != str(allocated[field]):
                raise ValueError(
                    f"Registry/allocation mismatch for {row['seedling_id']}: "
                    f"{field}"
                )

        seedlings_by_tray[tray_id].append(row)

    for tray_id, members in seedlings_by_tray.items():
        if not members:
            raise ValueError(f"Tray has no registered seedlings: {tray_id}")

    blocks = sorted({row["block_id"] for row in allocation})

    print("\n21-DAY SEEDLING SIMULATION")
    print("=" * 65)
    print(f"Start date:             {start_date}")
    print(f"Simulation duration:    Day 0 through Day 21")
    print(f"Blocks:                 {len(blocks)}")
    print(f"Trays:                  {len(trays)}")
    print(f"Seedlings:              {len(registry)}")
    print(f"Random seed:            {args.seed}")
    print(f"Assumed treatment effect: {args.treatment_effect_mm} mm")
    print(f"Output directory:       {output_dir}")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Generate block and tray characteristics
    # ---------------------------------------------------------

    block_effect = {
        block: rng.gauss(0, 0.025)
        for block in blocks
    }

    block_light = {
        block: rng.gauss(0, 18)
        for block in blocks
    }

    block_temperature = {
        block: rng.gauss(0, 0.8)
        for block in blocks
    }

    tray_effect = {
        tray_id: rng.gauss(0, 0.035)
        for tray_id in trays
    }

    tray_light = {
        tray_id: rng.gauss(0, 12)
        for tray_id in trays
    }

    soil_moisture_state = {
        tray_id: clamp(rng.gauss(0.30, 0.025), 0.20, 0.40)
        for tray_id in trays
    }

    # ---------------------------------------------------------
    # 2. Generate environmental observations
    # ---------------------------------------------------------

    environment_rows = []
    logger_rows = []

    # Save daily environmental values for growth simulation.
    daily_environment = {}

    timepoints = ["09:00", "12:00", "15:00"]

    for day in range(22):
        current_date = start_date + timedelta(days=day)

        for block in blocks:
            block_daily_temps = []

            # Temperature/RH logger: 15-minute intervals,
            # from 08:00 through 18:00 inclusive.
            for minute in range(8 * 60, 18 * 60 + 1, 15):
                hour = minute / 60

                diurnal = math.sin(
                    math.pi * (hour - 8) / 10
                )

                temperature = (
                    25.0
                    + block_temperature[block]
                    + 2.3 * diurnal
                    + rng.gauss(0, 0.35)
                )

                humidity = (
                    68.0
                    - 1.6 * (temperature - 25)
                    + rng.gauss(0, 2.0)
                )

                temperature = rounded(temperature)
                humidity = rounded(clamp(humidity, 35, 95))

                timestamp = datetime.combine(
                    current_date,
                    datetime.min.time()
                ) + timedelta(minutes=minute)

                if rng.random() < args.logger_missing_rate:
                    temperature_value = ""
                    humidity_value = ""
                else:
                    temperature_value = temperature
                    humidity_value = humidity

                logger_rows.append({
                    "block_id": block,
                    "timestamp": timestamp.isoformat(timespec="minutes"),
                    "temperature_c": temperature_value,
                    "relative_humidity_pct": humidity_value,
                    "logger_id": f"LOGGER_{block}"
                })

                block_daily_temps.append(temperature)

            block_mean_temp = sum(block_daily_temps) / len(
                block_daily_temps
            )

            for tray_id, tray in trays.items():
                if tray["block_id"] != block:
                    continue

                # Daily soil-moisture variation.
                soil_moisture_state[tray_id] = clamp(
                    0.85 * soil_moisture_state[tray_id]
                    + 0.15 * 0.30
                    + rng.gauss(0, 0.008),
                    0.18,
                    0.43
                )

                moisture = soil_moisture_state[tray_id]

                ppfd_values = []

                for timepoint in timepoints:
                    time_factor = {
                        "09:00": 0.78,
                        "12:00": 1.00,
                        "15:00": 0.84
                    }[timepoint]

                    ppfd = (
                        260 * time_factor
                        + block_light[block]
                        + tray_light[tray_id]
                        + rng.gauss(0, 12)
                    )

                    ppfd = rounded(clamp(ppfd, 60, 600))
                    ppfd_values.append(ppfd)

                    if rng.random() < args.environment_missing_rate:
                        ppfd_value = ""
                    else:
                        ppfd_value = ppfd

                    soil_value = ""
                    soil_temp_value = ""

                    if timepoint == "09:00":
                        soil_value = (
                            ""
                            if rng.random() < args.environment_missing_rate
                            else rounded(moisture, 4)
                        )

                    if timepoint == "12:00":
                        soil_temp = (
                            block_mean_temp
                            - 0.8
                            + rng.gauss(0, 0.5)
                        )

                        soil_temp_value = (
                            ""
                            if rng.random() < args.environment_missing_rate
                            else rounded(soil_temp)
                        )

                    environment_rows.append({
                        "block_id": block,
                        "tray_id": tray_id,
                        "day": day,
                        "timepoint": timepoint,
                        "ppfd_umol_m2_s": ppfd_value,
                        "soil_moisture": soil_value,
                        "soil_temperature_c": soil_temp_value,
                        "sensor_id": f"SENSOR_{tray_id}",
                        "operator": "SIMULATED"
                    })

                daily_environment[(tray_id, day)] = {
                    "ppfd": sum(ppfd_values) / len(ppfd_values),
                    "temperature": block_mean_temp,
                    "moisture": moisture
                }

    # ---------------------------------------------------------
    # 3. Generate seedling baseline characteristics
    # ---------------------------------------------------------

    seedling_state = {}

    for row in registry:
        seedling_id = row["seedling_id"]
        tray_id = row["tray_id"]
        block = row["block_id"]

        baseline_height = clamp(
            rng.gauss(42.0, 3.5),
            32.0,
            52.0
        )

        individual_growth_rate = rng.gauss(0.46, 0.065)

        seedling_state[seedling_id] = {
            "baseline": baseline_height,
            "height": baseline_height,
            "growth_rate": individual_growth_rate,
            "tray_id": tray_id,
            "block_id": block,
            "treatment": row["treatment"]
        }

    # ---------------------------------------------------------
    # 4. Generate daily growth and health observations
    # ---------------------------------------------------------

    growth_rows = []

    missing_growth_count = 0

    for day in range(22):
        current_date = start_date + timedelta(days=day)

        for row in registry:
            seedling_id = row["seedling_id"]
            state = seedling_state[seedling_id]

            tray_id = state["tray_id"]
            block = state["block_id"]

            if day > 0:
                env = daily_environment[(tray_id, day)]

                # Environmental effects are deliberately modest.
                light_effect = (
                    0.012 * (env["ppfd"] - 250) / 100
                )

                temperature_effect = (
                    -0.004 * (env["temperature"] - 25) ** 2
                )

                moisture_effect = (
                    0.35 * (env["moisture"] - 0.30)
                )

                treatment_effect_daily = (
                    args.treatment_effect_mm / 21.0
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
                    + treatment_effect_daily
                    + rng.gauss(0, 0.055)
                )

                daily_growth = max(0.05, daily_growth)
                state["height"] += daily_growth

            # Health status is simulated independently of missingness.
            health_status = "Healthy"

            env = daily_environment[(tray_id, day)]

            if (
                env["moisture"] < 0.22
                or env["moisture"] > 0.40
                or env["temperature"] > 31
            ):
                if rng.random() < 0.08:
                    health_status = "Mild_stress"

            measurement_missing = (
                rng.random() < args.growth_missing_rate
            )

            if measurement_missing:
                height_value = ""
                missing_reason = "Simulated measurement unavailable"
                missing_growth_count += 1
            else:
                height_value = rounded(state["height"])
                missing_reason = ""

            growth_rows.append({
                "seedling_id": seedling_id,
                "block_id": block,
                "tray_id": tray_id,
                "treatment": state["treatment"],
                "position": row["position"],
                "day": day,
                "measurement_date": current_date.isoformat(),
                "height_mm": height_value,
                "health_status": health_status,
                "missing_reason": missing_reason,
                "operator": "SIMULATED"
            })

    # ---------------------------------------------------------
    # 5. Event log
    # ---------------------------------------------------------

    # No operational incidents are assumed by default.
    event_rows = []

    # ---------------------------------------------------------
    # 6. Write outputs
    # ---------------------------------------------------------

    write_csv(
        output_dir / FILES["allocation"],
        list(allocation[0].keys()),
        allocation
    )

    write_csv(
        output_dir / FILES["registry"],
        list(registry[0].keys()),
        registry
    )

    write_csv(
        output_dir / FILES["growth"],
        HEADERS["growth"],
        growth_rows
    )

    write_csv(
        output_dir / FILES["environment"],
        HEADERS["environment"],
        environment_rows
    )

    write_csv(
        output_dir / FILES["logger"],
        HEADERS["logger"],
        logger_rows
    )

    write_csv(
        output_dir / FILES["events"],
        HEADERS["events"],
        event_rows
    )

    # ---------------------------------------------------------
    # 7. Simulation metadata
    # ---------------------------------------------------------

    metadata = {
        "dataset_type": "SYNTHETIC_SIMULATION",
        "not_empirical_data": True,
        "simulation_start_date": start_date.isoformat(),
        "simulation_end_date": (
            start_date + timedelta(days=21)
        ).isoformat(),
        "study_days": 22,
        "elapsed_days": 21,
        "random_seed": args.seed,
        "treatment_effect_assumption_mm": args.treatment_effect_mm,
        "missingness_rates": {
            "growth": args.growth_missing_rate,
            "environment": args.environment_missing_rate,
            "logger": args.logger_missing_rate
        },
        "design": {
            "blocks": len(blocks),
            "trays": len(trays),
            "seedlings": len(registry)
        },
        "model_assumptions": {
            "baseline_height_mean_mm": 42.0,
            "baseline_height_sd_mm": 3.5,
            "mean_daily_growth_mm": 0.46,
            "individual_growth_sd_mm": 0.065,
            "tray_growth_effect_sd": 0.035,
            "block_growth_effect_sd": 0.025,
            "daily_growth_noise_sd": 0.055,
            "treatment_effect_distribution": (
                "Constant total endpoint effect divided across 21 days"
            ),
            "environmental_effects": (
                "Illustrative assumed relationships, not empirically "
                "calibrated biological coefficients"
            ),
            "missingness": (
                "Independent random missingness at configured rates"
            )
        },
        "important_limitations": [
            "Generated values are not real experimental observations.",
            "Environmental coefficients are illustrative assumptions.",
            "The treatment effect is user-specified, not estimated.",
            "The event log is empty because no incidents are assumed.",
            "The simulation is not a validated biological growth model."
        ]
    }

    with open(
        output_dir / "simulation_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    # ---------------------------------------------------------
    # 8. Report
    # ---------------------------------------------------------

    print("\nSIMULATION COMPLETE")
    print("=" * 65)
    print(f"Growth records:       {len(growth_rows)}")
    print(f"Missing growth:       {missing_growth_count}")
    print(f"Environmental rows:   {len(environment_rows)}")
    print(f"Logger rows:          {len(logger_rows)}")
    print(f"Event rows:           {len(event_rows)}")
    print(f"Output:               {output_dir.resolve()}")

    print("\nGenerated files:")
    for filename in [
        FILES["allocation"],
        FILES["registry"],
        FILES["growth"],
        FILES["environment"],
        FILES["logger"],
        FILES["events"],
        "simulation_metadata.json"
    ]:
        print(f"  - {filename}")

    print("\n[IMPORTANT] All generated observations are SYNTHETIC.")
    print("They must not be reported as empirical experimental results.")


if __name__ == "__main__":
    main()
