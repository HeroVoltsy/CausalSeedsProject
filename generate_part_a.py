#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "seedling_pilot_data.csv"
OUT = ROOT / "reports/module1"
FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

if not DATA.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA}")

df = pd.read_csv(DATA)

required = [
    "seedling_id", "tray_id", "treatment", "shelf",
    "height_day0_mm", "height_day7_mm"
]
missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

for c in ["height_day0_mm", "height_day7_mm"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["growth_mm"] = df["height_day7_mm"] - df["height_day0_mm"]

# Integrity checks
assert df["seedling_id"].is_unique
assert df["tray_id"].notna().all()
assert df.groupby("tray_id")["treatment"].nunique().max() == 1
assert df.groupby("tray_id")["shelf"].nunique().max() == 1

complete = df.dropna(
    subset=["height_day0_mm", "height_day7_mm", "growth_mm"]
).copy()

# Tray is the treatment-assignment unit.
tray = (
    complete.groupby(["tray_id", "treatment", "shelf"])
    .agg(
        n_seedlings=("seedling_id", "size"),
        mean_growth_mm=("growth_mm", "mean"),
        sd_growth_mm=("growth_mm", "std"),
        mean_baseline_mm=("height_day0_mm", "mean"),
    )
    .reset_index()
)

tray.to_csv(TAB / "tray_level_summary.csv", index=False)

# Descriptive summary
summary = (
    complete.groupby("treatment")
    .agg(
        n_seedlings=("seedling_id", "size"),
        baseline_mean=("height_day0_mm", "mean"),
        baseline_sd=("height_day0_mm", "std"),
        day7_mean=("height_day7_mm", "mean"),
        growth_mean=("growth_mm", "mean"),
        growth_sd=("growth_mm", "std"),
    )
)
summary.to_csv(TAB / "treatment_summary.csv")

missingness = (
    df.groupby("treatment")
    .agg(
        total=("seedling_id", "size"),
        missing_day7=("height_day7_mm", lambda x: x.isna().sum()),
        observed_day7=("height_day7_mm", "count"),
    )
)
missingness.to_csv(TAB / "missingness_summary.csv")

# Equal-weight tray contrast: descriptive, not causal.
tray_arm = tray.groupby("treatment")["mean_growth_mm"]
tray_stats = tray_arm.agg(["mean", "std", "count"])

if not {"Additive", "Water"}.issubset(tray_stats.index):
    raise ValueError("Both treatment groups must be present.")

a = tray.loc[tray.treatment == "Additive", "mean_growth_mm"]
w = tray.loc[tray.treatment == "Water", "mean_growth_mm"]

difference = a.mean() - w.mean()
se = np.sqrt(a.var(ddof=1)/len(a) + w.var(ddof=1)/len(w))
df_welch = (
    (a.var(ddof=1)/len(a) + w.var(ddof=1)/len(w))**2
    /
    (
        (a.var(ddof=1)/len(a))**2/(len(a)-1)
        +
        (w.var(ddof=1)/len(w))**2/(len(w)-1)
    )
)
crit = stats.t.ppf(0.975, df_welch)
ci = (difference - crit*se, difference + crit*se)

contrast = pd.DataFrame([{
    "estimand": "Equal-weight mean of observed tray mean growth",
    "additive_trays": len(a),
    "water_trays": len(w),
    "difference_additive_minus_water_mm": difference,
    "standard_error": se,
    "welch_df": df_welch,
    "ci95_low": ci[0],
    "ci95_high": ci[1],
    "interpretation": "Descriptive uncertainty; not a causal confidence interval."
}])
contrast.to_csv(TAB / "tray_contrast.csv", index=False)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

colors = {"Additive": "#2878B5", "Water": "#D97932"}

# Figure 1: Baseline distribution
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for i, treatment in enumerate(["Water", "Additive"]):
    vals = df.loc[df.treatment == treatment, "height_day0_mm"].dropna()
    x = np.full(len(vals), i) + np.linspace(-0.07, 0.07, len(vals))
    ax.scatter(x, vals, alpha=.8, s=35, color=colors[treatment])
    ax.hlines(vals.mean(), i-.22, i+.22, linewidth=2, color="black")
ax.set_xticks([0, 1], ["Water", "Additive"])
ax.set_ylabel("Day 0 height (mm)")
ax.set_title("Baseline height by treatment")
ax.grid(axis="y", alpha=.25)
fig.savefig(FIG / "fig01_baseline.pdf")
plt.close(fig)

# Figure 2: Growth distribution by tray
fig, ax = plt.subplots(figsize=(9, 4.5))
order = tray.sort_values(["shelf", "tray_id"])["tray_id"].tolist()
for i, tid in enumerate(order):
    sub = complete[complete.tray_id == tid]
    treatment = sub.treatment.iloc[0]
    vals = sub.growth_mm.to_numpy()
    jitter = np.linspace(-.09, .09, len(vals))
    ax.scatter(i+jitter, vals, color=colors[treatment], s=28, alpha=.8)
    ax.scatter(i, vals.mean(), marker="_", s=220, color="black", linewidth=2)
ax.set_xticks(range(len(order)), order, rotation=45)
ax.set_ylabel("Day 0–7 growth (mm)")
ax.set_title("Individual growth observations within trays")
ax.grid(axis="y", alpha=.25)
fig.savefig(FIG / "fig02_growth_by_tray.pdf")
plt.close(fig)

# Figure 3: Shelf-stratified growth
fig, ax = plt.subplots(figsize=(7, 4.5))
shelves = ["Lower", "Middle", "Upper"]
width = .34
for j, treatment in enumerate(["Water", "Additive"]):
    means, ses = [], []
    for shelf in shelves:
        vals = complete.loc[
            (complete.shelf == shelf) &
            (complete.treatment == treatment), "growth_mm"
        ]
        means.append(vals.mean())
        ses.append(vals.std(ddof=1)/np.sqrt(len(vals)))
    x = np.arange(3) + (j-.5)*width
    ax.bar(x, means, width, yerr=ses, capsize=3,
           label=treatment, color=colors[treatment], alpha=.85)
ax.set_xticks(range(3), shelves)
ax.set_ylabel("Mean observed growth (mm)")
ax.set_title("Growth by shelf and treatment")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.25)
fig.savefig(FIG / "fig03_shelf_growth.pdf")
plt.close(fig)

# Figure 4: Tray means and equal-tray group means
fig, ax = plt.subplots(figsize=(7, 4.5))
for treatment in ["Water", "Additive"]:
    sub = tray[tray.treatment == treatment]
    x = 0 if treatment == "Water" else 1
    jitter = np.linspace(-.10, .10, len(sub))
    ax.scatter(x+jitter, sub.mean_growth_mm,
               color=colors[treatment], s=55, alpha=.85,
               label=f"{treatment} trays")
    ax.hlines(sub.mean_growth_mm.mean(), x-.22, x+.22,
              color="black", linewidth=2)
ax.set_xticks([0, 1], ["Water", "Additive"])
ax.set_ylabel("Tray mean growth (mm)")
ax.set_title("Treatment comparison at the assignment-unit level")
ax.grid(axis="y", alpha=.25)
fig.savefig(FIG / "fig04_tray_contrast.pdf")
plt.close(fig)

# Figure 5: Baseline versus growth
fig, ax = plt.subplots(figsize=(6.2, 4.5))
for treatment in ["Water", "Additive"]:
    sub = complete[complete.treatment == treatment]
    ax.scatter(sub.height_day0_mm, sub.growth_mm,
               color=colors[treatment], label=treatment, alpha=.85)
ax.set_xlabel("Day 0 height (mm)")
ax.set_ylabel("Day 0–7 growth (mm)")
ax.set_title("Baseline height and subsequent growth")
ax.legend(frameon=False)
ax.grid(alpha=.25)
fig.savefig(FIG / "fig05_baseline_growth.pdf")
plt.close(fig)

# Export compact LaTeX-ready numerical summary
with open(TAB / "part_a_results.tex", "w") as f:
    f.write("\\begin{tabular}{lrr}\\toprule\n")
    f.write("Quantity & Additive & Water \\\\\n\\midrule\n")
    for label, col in [
        ("Seedlings with observed growth", "n_seedlings"),
        ("Mean baseline height (mm)", "baseline_mean"),
        ("Mean seven-day growth (mm)", "growth_mean"),
    ]:
        f.write(
            f"{label} & "
            f"{summary.loc['Additive', col]:.2f} & "
            f"{summary.loc['Water', col]:.2f} \\\\\n"
        )
    f.write("\\bottomrule\\end{tabular}\n")

print("\nPART A FIGURE GENERATION COMPLETE")
print(f"Rows: {len(df)}")
print(f"Trays: {df.tray_id.nunique()}")
print(f"Complete paired observations: {len(complete)}")
print(f"Missing Day 7: {df.height_day7_mm.isna().sum()}")
print("\nTreatment summary:")
print(summary.round(3))
print("\nEqual-weight tray contrast, Additive - Water:")
print(contrast.round(4).to_string(index=False))
print(f"\nFigures: {FIG}")
print(f"Tables: {TAB}")
