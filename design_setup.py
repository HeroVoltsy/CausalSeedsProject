
#!/usr/bin/env python3

import argparse
import csv
import random
from pathlib import Path


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_design(
    outdir,
    blocks=8,
    trays_per_treatment=2,
    seedlings_per_tray=4,
    seed=20261220
):
    rng = random.Random(seed)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    allocation = []
    registry = []

    treatments = (
        ["Water"] * trays_per_treatment
        + ["Additive"] * trays_per_treatment
    )

    tray_counter = 1
    seedling_counter = 1

    for block_num in range(1, blocks + 1):
        block_id = f"B{block_num:02d}"

        randomized_treatments = treatments.copy()
        rng.shuffle(randomized_treatments)

        for position, treatment in enumerate(
            randomized_treatments, start=1
        ):
            tray_id = f"T{tray_counter:03d}"

            allocation.append({
                "block_id": block_id,
                "tray_id": tray_id,
                "position": position,
                "treatment": treatment
            })

            for _ in range(seedlings_per_tray):
                seedling_id = f"S{seedling_counter:03d}"

                registry.append({
                    "seedling_id": seedling_id,
                    "block_id": block_id,
                    "tray_id": tray_id,
                    "treatment": treatment,
                    "position": position
                })

                seedling_counter += 1

            tray_counter += 1

    write_csv(
        outdir / "allocation.csv",
        allocation,
        ["block_id", "tray_id", "position", "treatment"]
    )

    write_csv(
        outdir / "seedling_registry.csv",
        registry,
        [
            "seedling_id",
            "block_id",
            "tray_id",
            "treatment",
            "position"
        ]
    )

    growth_rows = []

    for seedling in registry:
        for day in range(22):
            growth_rows.append({
                **seedling,
                "day": day,
                "measurement_date": "",
                "height_mm": "",
                "health_status": "",
                "missing_reason": "",
                "operator": ""
            })

    write_csv(
        outdir / "growth_measurements_template.csv",
        growth_rows,
        [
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
    )

    logger_rows = []

    for block_num in range(1, blocks + 1):
        logger_rows.append({
            "block_id": f"B{block_num:02d}",
            "timestamp": "",
            "temperature_c": "",
            "relative_humidity_pct": "",
            "logger_id": ""
        })

    write_csv(
        outdir / "logger_data_template.csv",
        logger_rows,
        [
            "block_id",
            "timestamp",
            "temperature_c",
            "relative_humidity_pct",
            "logger_id"
        ]
    )

    environment_rows = []

    for item in allocation:
        for day in range(22):
            for timepoint in ["09:00", "12:00", "15:00"]:
                environment_rows.append({
                    "block_id": item["block_id"],
                    "tray_id": item["tray_id"],
                    "day": day,
                    "timepoint": timepoint,
                    "ppfd_umol_m2_s": "",
                    "soil_moisture": "",
                    "soil_temperature_c": "",
                    "sensor_id": "",
                    "operator": ""
                })

    write_csv(
        outdir / "environment_manual_template.csv",
        environment_rows,
        [
            "block_id",
            "tray_id",
            "day",
            "timepoint",
            "ppfd_umol_m2_s",
            "soil_moisture",
            "soil_temperature_c",
            "sensor_id",
            "operator"
        ]
    )

    event_rows = [{
        "event_id": "",
        "date": "",
        "day": "",
        "block_id": "",
        "tray_id": "",
        "seedling_id": "",
        "event_type": "",
        "description": "",
        "operator": ""
    }]

    write_csv(
        outdir / "event_log_template.csv",
        event_rows,
        [
            "event_id",
            "date",
            "day",
            "block_id",
            "tray_id",
            "seedling_id",
            "event_type",
            "description",
            "operator"
        ]
    )

    print("DESIGN GENERATED")
    print(f"Blocks: {blocks}")
    print(f"Trays: {tray_counter - 1}")
    print(f"Seedlings: {seedling_counter - 1}")
    print(f"Days: 0-21")
    print(f"Output: {outdir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--outdir", default="seedling_study_data")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument(
        "--trays-per-treatment",
        type=int,
        default=2
    )
    parser.add_argument(
        "--seedlings-per-tray",
        type=int,
        default=4
    )
    parser.add_argument("--seed", type=int, default=20261220)

    args = parser.parse_args()

    generate_design(
        args.outdir,
        args.blocks,
        args.trays_per_treatment,
        args.seedlings_per_tray,
        args.seed
    )
