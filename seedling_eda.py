from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    het_white
)
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
    OLSInfluence
)
from statsmodels.stats.stattools import jarque_bera


# ============================================================
# 0. CONFIGURATION
# ============================================================

DATA_PATH = Path("seedling_pilot_data.csv")
OUTPUT_DIR = Path("eda_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

EXPECTED_COLUMNS = [
    "seedling_id",
    "tray_id",
    "treatment",
    "shelf",
    "height_day0_mm",
    "height_day7_mm",
    "day7_note"
]

print("\n" + "=" * 65)
print("SEEDLING PILOT — EXPLORATORY DATA ANALYSIS")
print("=" * 65)


# ============================================================
# 1. DATA VALIDATION AND CLEANING
# ============================================================

df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = df.columns.str.strip()

# Repair the two known malformed records if the CSV parser
# placed their shelf values in the wrong columns.
#
# If the CSV has the expected columns but shelf is missing
# for these records, recover the known T12 shelf assignment.
if "shelf" in df.columns:
    df.loc[
        df["seedling_id"].isin(["S047", "S048"]) &
        df["shelf"].isna(),
        "shelf"
    ] = "Upper"

# Validate schema
missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

df = df[EXPECTED_COLUMNS].copy()

# Strip whitespace from categorical columns
for col in ["seedling_id", "tray_id", "treatment", "shelf"]:
    df[col] = df[col].astype("string").str.strip()

# Numeric conversion
for col in ["height_day0_mm", "height_day7_mm"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Basic integrity checks
assert df["seedling_id"].is_unique, "Duplicate seedling IDs detected."
assert df["tray_id"].notna().all(), "Missing tray IDs detected."
assert df["treatment"].notna().all(), "Missing treatment labels detected."

valid_treatments = {"Water", "Additive"}
valid_shelves = {"Lower", "Middle", "Upper"}

assert set(df["treatment"].dropna()).issubset(valid_treatments)
assert set(df["shelf"].dropna()).issubset(valid_shelves)

# Derive growth only when both measurements exist
df["growth_mm"] = (
    df["height_day7_mm"] - df["height_day0_mm"]
)

df.to_csv(OUTPUT_DIR / "cleaned_seedling_data.csv", index=False)

print("\nDATA SHAPE:", df.shape)
print("\nDATA TYPES:")
print(df.dtypes)

print("\nDUPLICATE SEEDLING IDS:")
print(df[df["seedling_id"].duplicated(keep=False)])

print("\nTRAY COUNTS:")
print(df.groupby("tray_id").size())

print("\nTREATMENT COUNTS:")
print(df["treatment"].value_counts())

print("\nSHELF COUNTS:")
print(df["shelf"].value_counts())


# ============================================================
# 2. DESCRIPTIVE STATISTICS AND MISSINGNESS
# ============================================================

print("\n" + "=" * 65)
print("DESCRIPTIVE STATISTICS")
print("=" * 65)

numeric_summary = df[
    ["height_day0_mm", "height_day7_mm", "growth_mm"]
].describe().T

print(numeric_summary)
numeric_summary.to_csv(OUTPUT_DIR / "numeric_summary.csv")

print("\nMISSINGNESS:")
missingness = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
})

print(missingness)
missingness.to_csv(OUTPUT_DIR / "missingness.csv")

print("\nMISSING DAY-7 RECORDS:")
print(
    df.loc[
        df["height_day7_mm"].isna(),
        ["seedling_id", "tray_id", "treatment", "shelf", "day7_note"]
    ]
)

print("\nSUMMARY BY TREATMENT:")
treatment_summary = df.groupby("treatment").agg(
    n=("seedling_id", "count"),
    baseline_mean=("height_day0_mm", "mean"),
    baseline_sd=("height_day0_mm", "std"),
    day7_mean=("height_day7_mm", "mean"),
    growth_mean=("growth_mm", "mean"),
    growth_sd=("growth_mm", "std")
)

print(treatment_summary)
treatment_summary.to_csv(
    OUTPUT_DIR / "treatment_summary.csv"
)

print("\nSUMMARY BY SHELF:")
shelf_summary = df.groupby("shelf").agg(
    n=("seedling_id", "count"),
    baseline_mean=("height_day0_mm", "mean"),
    growth_mean=("growth_mm", "mean"),
    growth_sd=("growth_mm", "std")
)

print(shelf_summary)
shelf_summary.to_csv(OUTPUT_DIR / "shelf_summary.csv")


# ============================================================
# 3. BASELINE-VERSUS-GROWTH ANALYSIS
# ============================================================

complete = df.dropna(
    subset=["height_day0_mm", "height_day7_mm", "growth_mm"]
).copy()

print("\n" + "=" * 65)
print("BASELINE VERSUS GROWTH")
print("=" * 65)

pearson_r, pearson_p = stats.pearsonr(
    complete["height_day0_mm"],
    complete["growth_mm"]
)

spearman_r, spearman_p = stats.spearmanr(
    complete["height_day0_mm"],
    complete["growth_mm"]
)

print(f"Pearson r:  {pearson_r:.4f}, p={pearson_p:.4f}")
print(f"Spearman r: {spearman_r:.4f}, p={spearman_p:.4f}")

# Paired baseline and day-7 measurements
paired_t, paired_p = stats.ttest_rel(
    complete["height_day7_mm"],
    complete["height_day0_mm"]
)

mean_change = complete["growth_mm"].mean()
sd_change = complete["growth_mm"].std(ddof=1)
n_change = len(complete)

ci_low, ci_high = stats.t.interval(
    confidence=0.95,
    df=n_change - 1,
    loc=mean_change,
    scale=stats.sem(complete["growth_mm"])
)

print(f"\nPaired t-test: t={paired_t:.4f}, p={paired_p:.4f}")
print(f"Mean growth: {mean_change:.3f} mm")
print(f"95% CI: [{ci_low:.3f}, {ci_high:.3f}] mm")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.scatterplot(
    data=complete,
    x="height_day0_mm",
    y="growth_mm",
    hue="treatment",
    style="shelf",
    ax=axes[0]
)

sns.regplot(
    data=complete,
    x="height_day0_mm",
    y="growth_mm",
    scatter=False,
    ci=95,
    ax=axes[0],
    color="black"
)

axes[0].set_title("Baseline Height vs. Growth")

sns.scatterplot(
    data=complete,
    x="height_day0_mm",
    y="height_day7_mm",
    hue="treatment",
    style="shelf",
    ax=axes[1]
)

axes[1].plot(
    [complete["height_day0_mm"].min(),
     complete["height_day0_mm"].max()],
    [complete["height_day0_mm"].min(),
     complete["height_day0_mm"].max()],
    linestyle="--",
    color="black",
    label="No change"
)

axes[1].set_title("Baseline vs. Day-7 Height")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "baseline_growth.png", dpi=300)
plt.close()


# ============================================================
# 4. TREATMENT, SHELF, AND TRAY COMPARISONS
# ============================================================

print("\n" + "=" * 65)
print("GROUP COMPARISONS")
print("=" * 65)

print("\nTREATMENT × SHELF:")
treatment_shelf = complete.pivot_table(
    index="shelf",
    columns="treatment",
    values="growth_mm",
    aggfunc=["mean", "std", "count"]
)

print(treatment_shelf)
treatment_shelf.to_csv(
    OUTPUT_DIR / "treatment_shelf_comparison.csv"
)

print("\nTRAY-LEVEL GROWTH:")
tray_summary = complete.groupby(
    ["tray_id", "treatment", "shelf"]
).agg(
    n=("growth_mm", "count"),
    mean_growth=("growth_mm", "mean"),
    sd_growth=("growth_mm", "std"),
    mean_baseline=("height_day0_mm", "mean")
).reset_index()

print(tray_summary)
tray_summary.to_csv(
    OUTPUT_DIR / "tray_summary.csv",
    index=False
)

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=complete,
    x="tray_id",
    y="growth_mm",
    hue="treatment"
)

sns.stripplot(
    data=complete,
    x="tray_id",
    y="growth_mm",
    color="black",
    alpha=0.6,
    jitter=True
)

plt.title("Growth Distribution by Tray")
plt.ylabel("Growth (mm)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "growth_by_tray.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=complete,
    x="shelf",
    y="growth_mm",
    hue="treatment",
    order=["Lower", "Middle", "Upper"]
)

sns.stripplot(
    data=complete,
    x="shelf",
    y="growth_mm",
    color="black",
    alpha=0.5,
    jitter=True,
    order=["Lower", "Middle", "Upper"]
)

plt.title("Growth by Shelf and Treatment")
plt.ylabel("Growth (mm)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "growth_by_shelf.png", dpi=300)
plt.close()


# ============================================================
# 5. OLS REGRESSION
# ============================================================

print("\n" + "=" * 65)
print("OLS REGRESSION")
print("=" * 65)

# Growth model: adjusted associations, not causal effects.
ols_model = smf.ols(
    formula=(
        "growth_mm ~ height_day0_mm "
        "+ C(treatment) + C(shelf)"
    ),
    data=complete
).fit()

print(ols_model.summary())

with open(OUTPUT_DIR / "ols_summary.txt", "w") as f:
    f.write(ols_model.summary().as_text())

# ANCOVA-style sensitivity model:
# day-7 height adjusted for baseline height.
ancova_model = smf.ols(
    formula=(
        "height_day7_mm ~ height_day0_mm "
        "+ C(treatment) + C(shelf)"
    ),
    data=complete
).fit()

print("\nANCOVA-STYLE SENSITIVITY MODEL:")
print(ancova_model.summary())

with open(OUTPUT_DIR / "ancova_summary.txt", "w") as f:
    f.write(ancova_model.summary().as_text())


# ============================================================
# 6. MULTICOLLINEARITY AND INFLUENCE DIAGNOSTICS
# ============================================================

print("\n" + "=" * 65)
print("OLS DIAGNOSTICS")
print("=" * 65)

X = ols_model.model.exog
exog_names = ols_model.model.exog_names

vif = pd.DataFrame({
    "variable": exog_names,
    "VIF": [
        variance_inflation_factor(X, i)
        for i in range(X.shape[1])
    ]
})

print("\nVARIANCE INFLATION FACTORS:")
print(vif)

vif.to_csv(OUTPUT_DIR / "vif.csv", index=False)

# Residual normality
shapiro_stat, shapiro_p = stats.shapiro(
    ols_model.resid
)

jb_stat, jb_p, skew, kurtosis = jarque_bera(
    ols_model.resid
)

print("\nRESIDUAL NORMALITY:")
print(f"Shapiro-Wilk: W={shapiro_stat:.4f}, p={shapiro_p:.4f}")
print(f"Jarque-Bera:  JB={jb_stat:.4f}, p={jb_p:.4f}")
print(f"Skewness: {skew:.4f}")
print(f"Kurtosis: {kurtosis:.4f}")

# Heteroscedasticity
bp_stat, bp_p, _, _ = het_breuschpagan(
    ols_model.resid,
    ols_model.model.exog
)

print("\nBREUSCH-PAGAN:")
print(f"LM={bp_stat:.4f}, p={bp_p:.4f}")

try:
    white_stat, white_p, _, _ = het_white(
        ols_model.resid,
        ols_model.model.exog
    )
    print("\nWHITE TEST:")
    print(f"LM={white_stat:.4f}, p={white_p:.4f}")
except Exception as e:
    print("\nWHITE TEST UNAVAILABLE:", e)

# Influence diagnostics
influence = OLSInfluence(ols_model)

influence_df = pd.DataFrame({
    "seedling_id": complete["seedling_id"].values,
    "cooks_distance": influence.cooks_distance[0],
    "leverage": influence.hat_matrix_diag,
    "studentized_residual": influence.resid_studentized_external
})

n = len(complete)
p = X.shape[1]

influence_df["high_cooks_distance"] = (
    influence_df["cooks_distance"] > 4 / n
)

influence_df["high_leverage"] = (
    influence_df["leverage"] > 2 * p / n
)

print("\nPOTENTIAL INFLUENTIAL OBSERVATIONS:")
print(
    influence_df[
        influence_df["high_cooks_distance"] |
        influence_df["high_leverage"]
    ]
)

influence_df.to_csv(
    OUTPUT_DIR / "influence_diagnostics.csv",
    index=False
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.scatterplot(
    x=ols_model.fittedvalues,
    y=ols_model.resid,
    ax=axes[0]
)

axes[0].axhline(0, linestyle="--", color="black")
axes[0].set_xlabel("Fitted values")
axes[0].set_ylabel("Residuals")
axes[0].set_title("Residuals vs Fitted")

sm.qqplot(
    ols_model.resid,
    line="45",
    ax=axes[1]
)

axes[1].set_title("OLS Residual Q-Q Plot")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "ols_diagnostics.png", dpi=300)
plt.close()


# ============================================================
# 7. ROBUST AND TRAY-CLUSTERED STANDARD ERRORS
# ============================================================

print("\n" + "=" * 65)
print("ROBUST STANDARD ERRORS")
print("=" * 65)

# HC3 heteroscedasticity-robust covariance
hc3_model = ols_model.get_robustcov_results(
    cov_type="HC3"
)

print("\nHC3 ROBUST RESULTS:")
print(hc3_model.summary())

# Cluster standard errors at tray level.
# Treatment is assigned at tray level, so seedlings within
# a tray are not independent treatment assignments.
cluster_model = ols_model.get_robustcov_results(
    cov_type="cluster",
    groups=complete["tray_id"],
    use_correction=True
)

print("\nTRAY-CLUSTERED RESULTS:")
print(cluster_model.summary())

# Export comparable coefficient tables
coef_comparison = pd.DataFrame({
    "term": exog_names,
    "OLS_coef": ols_model.params.values,
    "OLS_SE": ols_model.bse.values,
    "HC3_SE": hc3_model.bse,
    "Cluster_SE": cluster_model.bse
})

print("\nCOEFFICIENT COMPARISON:")
print(coef_comparison)

coef_comparison.to_csv(
    OUTPUT_DIR / "standard_error_comparison.csv",
    index=False
)


# ============================================================
# 8. TRAY-LEVEL WELCH COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("TRAY-LEVEL WELCH COMPARISON")
print("=" * 65)

tray_water = tray_summary.loc[
    tray_summary["treatment"] == "Water",
    "mean_growth"
].dropna()

tray_additive = tray_summary.loc[
    tray_summary["treatment"] == "Additive",
    "mean_growth"
].dropna()

welch_stat, welch_p = stats.ttest_ind(
    tray_additive,
    tray_water,
    equal_var=False
)

difference = tray_additive.mean() - tray_water.mean()

# Welch-Satterthwaite confidence interval
n1, n0 = len(tray_additive), len(tray_water)
v1 = tray_additive.var(ddof=1)
v0 = tray_water.var(ddof=1)

se_diff = np.sqrt(v1 / n1 + v0 / n0)

df_welch = (
    (v1 / n1 + v0 / n0) ** 2
    /
    (
        (v1 / n1) ** 2 / (n1 - 1)
        +
        (v0 / n0) ** 2 / (n0 - 1)
    )
)

critical = stats.t.ppf(0.975, df_welch)

welch_ci = (
    difference - critical * se_diff,
    difference + critical * se_diff
)

print(f"Water trays: {n0}")
print(f"Additive trays: {n1}")
print(f"Water mean tray growth: {tray_water.mean():.3f} mm")
print(f"Additive mean tray growth: {tray_additive.mean():.3f} mm")
print(f"Difference: {difference:.3f} mm")
print(f"95% CI: [{welch_ci[0]:.3f}, {welch_ci[1]:.3f}]")
print(f"Welch t={welch_stat:.4f}, df={df_welch:.2f}, p={welch_p:.4f}")


# ============================================================
# 9. MIXED-EFFECTS MODEL AND ICC
# ============================================================

print("\n" + "=" * 65)
print("MIXED-EFFECTS MODEL")
print("=" * 65)

# Random intercept for tray.
# This accounts for shared tray-level variation.
mixed_formula = (
    "growth_mm ~ height_day0_mm "
    "+ C(treatment) + C(shelf)"
)

try:
    mixed_model = smf.mixedlm(
        formula=mixed_formula,
        data=complete,
        groups=complete["tray_id"],
        re_formula="1"
    )

    mixed_result = mixed_model.fit(
        reml=True,
        method="lbfgs",
        maxiter=2000
    )

    print(mixed_result.summary())

    with open(OUTPUT_DIR / "mixed_model_summary.txt", "w") as f:
        f.write(mixed_result.summary().as_text())

    tray_variance = float(
        mixed_result.cov_re.iloc[0, 0]
    )

    residual_variance = float(
        mixed_result.scale
    )

    icc = tray_variance / (
        tray_variance + residual_variance
    )

    print(f"\nTray variance: {tray_variance:.6f}")
    print(f"Residual variance: {residual_variance:.6f}")
    print(f"ICC: {icc:.4f}")

    with open(OUTPUT_DIR / "icc.txt", "w") as f:
        f.write(f"Tray variance: {tray_variance}\n")
        f.write(f"Residual variance: {residual_variance}\n")
        f.write(f"ICC: {icc}\n")

except Exception as e:
    print("\nMIXED MODEL FAILED OR DID NOT CONVERGE:")
    print(repr(e))


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("EDA COMPLETE")
print("=" * 65)

print(f"Outputs saved to: {OUTPUT_DIR.resolve()}")
