from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path("seedling_simulated_outputs")
INPUT = BASE / "seedling_endpoint_results.csv"
OUT = BASE / "missingness_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Retain all seedlings with an observed Day 21 endpoint.
df = df[df["height_day21_mm"].notna()].copy()

required = [
    "seedling_id", "block_id", "tray_id", "treatment",
    "height_day0_mm", "height_day21_mm"
]
missing_columns = [c for c in required if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

missing_baseline = df["height_day0_mm"].isna()
observed_baseline = df.loc[~missing_baseline, "height_day0_mm"]

print("TOTAL WITH DAY 21:", len(df))
print("MISSING DAY 0:", int(missing_baseline.sum()))
print("MISSING DAY 21:", int(df["height_day21_mm"].isna().sum()))
print("\nINCOMPLETE BASELINE RECORDS")
print(
    df.loc[missing_baseline, [
        "seedling_id", "block_id", "tray_id",
        "treatment", "height_day21_mm"
    ]].to_string(index=False)
)

baseline_mean = observed_baseline.mean()
baseline_sd = observed_baseline.std(ddof=1)

print(f"\nObserved baseline mean: {baseline_mean:.3f} mm")
print(f"Observed baseline SD:   {baseline_sd:.3f} mm")

vc = {"tray": "0 + C(tray_id)"}
results = []

def fit_model(data, label, include_baseline=True):
    formula = (
        "height_day21_mm ~ C(treatment) + baseline_centered"
        if include_baseline
        else "height_day21_mm ~ C(treatment)"
    )

    model = smf.mixedlm(
        formula,
        data=data,
        groups=data["block_id"],
        re_formula="1",
        vc_formula=vc
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(
            reml=True,
            method="lbfgs",
            maxiter=1000,
            disp=False
        )

    term = "C(treatment)[T.Water]"

    results.append({
        "analysis": label,
        "n": len(data),
        "imputed_baseline_n": int(data["height_day0_mm"].isna().sum()),
        "water_minus_additive_mm": fitted.params[term],
        "standard_error": fitted.bse[term],
        "p_value": fitted.pvalues[term],
        "ci_lower": fitted.conf_int().loc[term, 0],
        "ci_upper": fitted.conf_int().loc[term, 1],
        "converged": fitted.converged
    })

    print(f"\n{label}")
    print(f"Converged: {fitted.converged}")
    print(f"Water - Additive: {fitted.params[term]:.4f} mm")
    print(f"SE: {fitted.bse[term]:.4f}")
    print(f"p-value: {fitted.pvalues[term]:.4f}")
    print(
        "95% CI:",
        fitted.conf_int().loc[term].round(4).tolist()
    )

    return fitted

# 1. Complete-case ANCOVA: 125 seedlings.
complete = df.dropna(subset=["height_day0_mm"]).copy()
complete["baseline_centered"] = (
    complete["height_day0_mm"] - baseline_mean
)

fit_model(
    complete,
    "Complete-case ANCOVA",
    include_baseline=True
)

# 2. All 128 seedlings, endpoint-only model.
endpoint_only = df.copy()

fit_model(
    endpoint_only,
    "All seedlings: endpoint-only model",
    include_baseline=False
)

# 3. Imputation stress tests.
# Replace missing baseline values with the observed mean,
# then repeat with the mean shifted by +/- 1 observed SD.
scenarios = {
    "Mean baseline imputation": baseline_mean,
    "Low baseline scenario (-1 SD)": baseline_mean - baseline_sd,
    "High baseline scenario (+1 SD)": baseline_mean + baseline_sd
}

for label, value in scenarios.items():
    imputed = df.copy()
    imputed["height_day0_mm"] = (
        imputed["height_day0_mm"].fillna(value)
    )
    imputed["baseline_centered"] = (
        imputed["height_day0_mm"] - baseline_mean
    )

    fit_model(
        imputed,
        label,
        include_baseline=True
    )

# Export results.
summary = pd.DataFrame(results)
summary.to_csv(
    OUT / "missingness_sensitivity_results.csv",
    index=False
)

print("\nSENSITIVITY SUMMARY")
print(summary.to_string(index=False))

print("\nSaved:", OUT / "missingness_sensitivity_results.csv")
