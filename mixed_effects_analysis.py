from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path("seedling_simulated_outputs")
INPUT = BASE / "seedling_endpoint_results.csv"
OUT = BASE / "mixed_effects"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Retain complete baseline and endpoint records
df = df[df["endpoint_status"] == "Complete"].copy()

required = [
    "seedling_id", "block_id", "tray_id", "treatment",
    "height_day0_mm", "height_day21_mm", "growth_mm"
]

if df[required].isna().any().any():
    raise ValueError("Unexpected missing values in complete records.")

if df["seedling_id"].duplicated().any():
    raise ValueError("Duplicate seedling IDs.")

# Verify nesting and treatment consistency
tray_check = df.groupby("tray_id").agg(
    n_blocks=("block_id", "nunique"),
    n_treatments=("treatment", "nunique"),
    n_seedlings=("seedling_id", "nunique")
)

if (tray_check["n_blocks"] != 1).any():
    raise ValueError("A tray appears in multiple blocks.")

if (tray_check["n_treatments"] != 1).any():
    raise ValueError("A tray has multiple treatment assignments.")

print("COMPLETE ENDPOINT DATA")
print("=" * 60)
print("Seedlings:", len(df))
print("Trays:", df["tray_id"].nunique())
print("Blocks:", df["block_id"].nunique())
print("\nTreatment counts:")
print(df.groupby("treatment").size())

# Center baseline height for interpretable intercept
df["baseline_centered"] = (
    df["height_day0_mm"] - df["height_day0_mm"].mean()
)

# Random intercept for block; tray variance component nested in block
vc = {"tray": "0 + C(tray_id)"}

# Primary baseline-adjusted mixed-effects ANCOVA
model = smf.mixedlm(
    "height_day21_mm ~ C(treatment) + baseline_centered",
    data=df,
    groups=df["block_id"],
    re_formula="1",
    vc_formula=vc
)

result = model.fit(reml=True, method="lbfgs")

print("\nPRIMARY MIXED-EFFECTS ANCOVA")
print("=" * 60)
print(result.summary())

# Extract variance components
block_var = float(result.cov_re.iloc[0, 0])
tray_var = float(result.vcomp[0])
residual_var = float(result.scale)

total_var = block_var + tray_var + residual_var

icc_block = block_var / total_var
icc_tray = tray_var / total_var
icc_same_tray = (block_var + tray_var) / total_var

print("\nVARIANCE DECOMPOSITION")
print("=" * 60)
print(f"Block variance:       {block_var:.6f}")
print(f"Tray variance:        {tray_var:.6f}")
print(f"Residual variance:    {residual_var:.6f}")
print(f"Total variance:       {total_var:.6f}")

print("\nINTRACLASS CORRELATIONS")
print("=" * 60)
print(f"Block ICC:             {icc_block:.4f}")
print(f"Tray-level ICC:        {icc_tray:.4f}")
print(f"Same-tray correlation: {icc_same_tray:.4f}")

# Secondary growth-score model
growth_model = smf.mixedlm(
    "growth_mm ~ C(treatment) + baseline_centered",
    data=df,
    groups=df["block_id"],
    re_formula="1",
    vc_formula=vc
)

growth_result = growth_model.fit(reml=True, method="lbfgs")

print("\nSECONDARY GROWTH-SCORE MIXED MODEL")
print("=" * 60)
print(growth_result.summary())

# Save outputs
df.to_csv(OUT / "analysis_dataset.csv", index=False)

with open(OUT / "ancova_summary.txt", "w") as f:
    f.write(result.summary().as_text())

with open(OUT / "growth_model_summary.txt", "w") as f:
    f.write(growth_result.summary().as_text())

variance = pd.DataFrame([{
    "block_variance": block_var,
    "tray_variance": tray_var,
    "residual_variance": residual_var,
    "total_variance": total_var,
    "block_icc": icc_block,
    "tray_icc": icc_tray,
    "same_tray_correlation": icc_same_tray
}])

variance.to_csv(OUT / "variance_decomposition.csv", index=False)

print("\nSaved outputs to:", OUT)
