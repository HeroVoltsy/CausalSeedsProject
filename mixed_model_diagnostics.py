from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

BASE = Path("seedling_simulated_outputs")
INPUT = BASE / "seedling_endpoint_results.csv"
OUT = BASE / "mixed_effects" / "diagnostics"

OUT.mkdir(parents=True, exist_ok=True)

# Load complete endpoint records
df = pd.read_csv(INPUT)
df = df[df["endpoint_status"] == "Complete"].copy()

df["baseline_centered"] = (
    df["height_day0_mm"] - df["height_day0_mm"].mean()
)

formula = (
    "height_day21_mm ~ C(treatment) + baseline_centered"
)

vc = {"tray": "0 + C(tray_id)"}

model = smf.mixedlm(
    formula,
    data=df,
    groups=df["block_id"],
    re_formula="1",
    vc_formula=vc
)

result = model.fit(reml=True, method="lbfgs")

# Conditional fitted values and residuals
df["fitted"] = result.fittedvalues
df["residual"] = result.resid
df["standardized_residual"] = (
    df["residual"] / np.sqrt(result.scale)
)

print("\nMODEL CONVERGENCE:", result.converged)

# Residual normality
print("\nSHAPIRO-WILK TEST")
print(stats.shapiro(df["residual"]))

print("\nRESIDUAL SUMMARY")
print(df["residual"].describe())

print("\nLARGEST STANDARDIZED RESIDUALS")
print(
    df.assign(
        abs_residual=df["standardized_residual"].abs()
    )
    .nlargest(10, "abs_residual")[
        ["seedling_id", "tray_id", "block_id",
         "standardized_residual"]
    ].to_string(index=False)
)

# Residual versus fitted plot
plt.figure(figsize=(8, 5))
plt.scatter(df["fitted"], df["residual"])
plt.axhline(0, linestyle="--")
plt.xlabel("Conditional fitted height (mm)")
plt.ylabel("Residual (mm)")
plt.title("Residuals vs fitted values")
plt.tight_layout()
plt.savefig(OUT / "residuals_vs_fitted.png", dpi=300)
plt.close()

# Q-Q plot
plt.figure(figsize=(8, 5))
stats.probplot(df["residual"], dist="norm", plot=plt)
plt.title("Normal Q-Q plot")
plt.tight_layout()
plt.savefig(OUT / "residual_qq.png", dpi=300)
plt.close()

# Residual histogram
plt.figure(figsize=(8, 5))
plt.hist(df["residual"], bins=15, edgecolor="black")
plt.xlabel("Residual (mm)")
plt.ylabel("Frequency")
plt.title("Residual distribution")
plt.tight_layout()
plt.savefig(OUT / "residual_distribution.png", dpi=300)
plt.close()

df.to_csv(OUT / "residual_diagnostics.csv", index=False)

# Leave-one-tray-out sensitivity
print("\nLEAVE-ONE-TRAY-OUT ANALYSIS")

loo_results = []

for tray in sorted(df["tray_id"].unique()):
    reduced = df[df["tray_id"] != tray].copy()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            fit = smf.mixedlm(
                formula,
                data=reduced,
                groups=reduced["block_id"],
                re_formula="1",
                vc_formula=vc
            ).fit(
                reml=True,
                method="lbfgs",
                maxiter=500,
                disp=False
            )

        term = "C(treatment)[T.Water]"

        loo_results.append({
            "excluded_tray": tray,
            "treatment_effect": fit.params[term],
            "converged": fit.converged
        })

    except Exception as exc:
        print(f"Warning for {tray}: {exc}")
        loo_results.append({
            "excluded_tray": tray,
            "treatment_effect": np.nan,
            "converged": False
        })

loo = pd.DataFrame(loo_results)
loo.to_csv(OUT / "leave_one_tray_out.csv", index=False)

print(loo.to_string(index=False))

print("\nLEAVE-ONE-TRAY-OUT EFFECT RANGE")
print(loo["treatment_effect"].agg(["min", "max", "mean", "std"]))

# Block-fixed OLS with tray-clustered standard errors
fixed = smf.ols(
    "height_day21_mm ~ C(treatment) "
    "+ baseline_centered + C(block_id)",
    data=df
).fit(
    cov_type="cluster",
    cov_kwds={
        "groups": df["tray_id"],
        "use_correction": True
    }
)

print("\nBLOCK-FIXED OLS WITH TRAY-CLUSTERED SE")
print(fixed.summary())

# Model comparison
term = "C(treatment)[T.Water]"

comparison = pd.DataFrame([
    {
        "model": "Mixed-effects ANCOVA",
        "effect": result.params[term],
        "standard_error": result.bse[term],
        "p_value": result.pvalues[term]
    },
    {
        "model": "Block-fixed OLS, tray-clustered SE",
        "effect": fixed.params[term],
        "standard_error": fixed.bse[term],
        "p_value": fixed.pvalues[term]
    }
])

comparison.to_csv(OUT / "model_comparison.csv", index=False)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nAll diagnostic outputs saved to:", OUT)
