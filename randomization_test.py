import itertools
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("seedling_simulated_outputs/causal_analysis")
INPUT = DATA / "tray_endpoint_growth.csv"

# Load tray-level outcomes
df = pd.read_csv(INPUT)

# Validate randomized-block design
blocks = sorted(df["block_id"].unique())

for block in blocks:
    group = df[df["block_id"] == block]

    if len(group) != 4:
        raise ValueError(f"{block}: expected 4 trays.")

    if group["treatment"].value_counts().to_dict() != {
        "Additive": 2,
        "Water": 2
    }:
        raise ValueError(
            f"{block}: expected 2 Additive and 2 Water trays."
        )

# Observed statistic: equal-weighted mean of block contrasts
def treatment_statistic(data, assignment):
    contrasts = []

    for block in blocks:
        group = data[data["block_id"] == block].copy()

        group["assigned"] = assignment[block]

        additive_mean = group.loc[
            group["assigned"] == "Additive",
            "mean_growth_mm"
        ].mean()

        water_mean = group.loc[
            group["assigned"] == "Water",
            "mean_growth_mm"
        ].mean()

        contrasts.append(additive_mean - water_mean)

    return np.mean(contrasts)


observed_assignment = {}

for block in blocks:
    group = (
        df[df["block_id"] == block]
        .sort_values("tray_id")
    )

    observed_assignment[block] = group["treatment"].tolist()

observed = treatment_statistic(df, observed_assignment)

# Enumerate all 6 possible assignments per block
block_assignments = {}

for block in blocks:
    group = (
        df[df["block_id"] == block]
        .sort_values("tray_id")
    )

    trays = list(group.index)

    assignments = []

    for additive_indices in itertools.combinations(trays, 2):
        labels = ["Water"] * 4

        for idx in additive_indices:
            labels[trays.index(idx)] = "Additive"

        assignments.append(labels)

    block_assignments[block] = assignments

# Exact enumeration: 6^8 = 1,679,616 assignments
distribution = []

for allocation in itertools.product(
    *[block_assignments[b] for b in blocks]
):
    assignment = dict(zip(blocks, allocation))
    statistic = treatment_statistic(df, assignment)
    distribution.append(statistic)

distribution = np.asarray(distribution)

# Two-sided exact randomization p-value
tolerance = 1e-12

p_value = np.mean(
    np.abs(distribution) >= abs(observed) - tolerance
)

# Randomization distribution summaries
print("\nEXACT BLOCKED RANDOMIZATION TEST")
print("=" * 65)

print(f"Number of blocks: {len(blocks)}")
print("Trays per block: 4")
print("Additive trays per block: 2")
print("Possible allocations per block: 6")
print(f"Total allocations: {len(distribution):,}")

print(f"\nObserved effect: {observed:.6f} mm")
print(f"Null distribution mean: {distribution.mean():.6f} mm")
print(f"Null distribution SD: {distribution.std():.6f} mm")
print(f"Null distribution minimum: {distribution.min():.6f} mm")
print(f"Null distribution maximum: {distribution.max():.6f} mm")

print(f"\nExact two-sided p-value: {p_value:.6f}")

# Save randomization distribution and summary
pd.DataFrame({
    "randomization_effect_mm": distribution
}).to_csv(DATA / "randomization_distribution.csv", index=False)

pd.DataFrame([{
    "observed_effect_mm": observed,
    "randomization_mean_mm": distribution.mean(),
    "randomization_sd_mm": distribution.std(),
    "randomization_min_mm": distribution.min(),
    "randomization_max_mm": distribution.max(),
    "exact_two_sided_p_value": p_value,
    "number_of_allocations": len(distribution),
    "number_of_blocks": len(blocks),
}]).to_csv(
    DATA / "randomization_test_results.csv",
    index=False
)

print(f"\nResults saved to: {DATA}")
