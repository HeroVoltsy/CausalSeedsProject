import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf

DATA = Path("seedling_simulated_outputs")
OUT = DATA / "causal_analysis"
OUT.mkdir(parents=True, exist_ok=True)

endpoint = pd.read_csv(DATA / "seedling_endpoint_results.csv")

# Retain complete Day 0–Day 21 endpoints
complete = endpoint[
    endpoint["endpoint_status"].eq("Complete")
].copy()

complete["growth_mm"] = pd.to_numeric(
    complete["growth_mm"], errors="coerce"
)
complete = complete.dropna(subset=["growth_mm"])

# Experimental unit = tray
tray = (
    complete.groupby(
        ["block_id", "tray_id", "treatment"],
        as_index=False
    )
    .agg(
        mean_growth_mm=("growth_mm", "mean"),
        n_seedlings=("growth_mm", "count"),
        sd_growth_mm=("growth_mm", "std")
    )
)

# Verify balanced randomized-block structure
counts = tray.groupby(
    ["block_id", "treatment"]
).size().unstack()

print("\nTRAY COUNTS PER BLOCK AND TREATMENT")
print(counts)

if counts.isna().any().any() or not (counts == 2).all().all():
    raise ValueError("Expected two trays per treatment in every block.")

# Treatment-level descriptive statistics
print("\nTRAY-LEVEL TREATMENT SUMMARY")
print(
    tray.groupby("treatment")["mean_growth_mm"]
    .agg(["count", "mean", "std"])
)

# Calculate within-block treatment means
block_means = (
    tray.groupby(["block_id", "treatment"])["mean_growth_mm"]
    .mean()
    .unstack()
)

block_means["contrast_additive_minus_water"] = (
    block_means["Additive"] - block_means["Water"]
)

contrasts = block_means["contrast_additive_minus_water"]

print("\nBLOCK-LEVEL TREATMENT CONTRASTS")
print(block_means.round(4))

# Primary estimate: equal-weighted mean of eight block contrasts
estimate = contrasts.mean()
se = stats.sem(contrasts)
df = len(contrasts) - 1
critical = stats.t.ppf(0.975, df)

ci_low = estimate - critical * se
ci_high = estimate + critical * se

test = stats.ttest_1samp(contrasts, popmean=0)

print("\nPRIMARY BLOCK-ADJUSTED TREATMENT ESTIMATE")
print("=" * 60)
print(f"Additive - Water: {estimate:.4f} mm")
print(f"Standard error:   {se:.4f} mm")
print(f"95% CI:           [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Paired t:         {test.statistic:.4f}")
print(f"Degrees freedom:  {df}")
print(f"P-value:          {test.pvalue:.4f}")

# Equivalent block-fixed-effect regression on tray means
model = smf.ols(
    "mean_growth_mm ~ C(treatment) + C(block_id)",
    data=tray
).fit()

print("\nBLOCK-FIXED-EFFECT OLS")
print(model.summary())

# Save outputs
tray.to_csv(OUT / "tray_endpoint_growth.csv", index=False)
block_means.to_csv(OUT / "block_treatment_contrasts.csv")

pd.DataFrame([{
    "estimand": "Additive minus Water",
    "estimate_mm": estimate,
    "standard_error": se,
    "ci95_lower": ci_low,
    "ci95_upper": ci_high,
    "paired_t": test.statistic,
    "degrees_freedom": df,
    "p_value": test.pvalue,
    "n_blocks": len(contrasts),
    "n_trays": len(tray),
    "n_seedlings": len(complete)
}]).to_csv(OUT / "primary_treatment_effect.csv", index=False)

print(f"\nOutputs saved to: {OUT}")
