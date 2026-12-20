from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

BASE = Path("seedling_simulated_outputs")
PCA_FILE = BASE / "environmental_pca" / "pca_scores.csv"
GROWTH_FILE = BASE / "causal_analysis" / "tray_endpoint_growth.csv"
OUT = BASE / "environment_growth"

OUT.mkdir(parents=True, exist_ok=True)

pca = pd.read_csv(PCA_FILE)
growth = pd.read_csv(GROWTH_FILE)

print("PCA columns:", pca.columns.tolist())
print("Growth columns:", growth.columns.tolist())

# Merge without duplicating treatment column
df = growth.merge(
    pca.drop(columns=["treatment"], errors="ignore"),
    on=["tray_id", "block_id"],
    how="inner",
    validate="one_to_one"
)

# Verify treatment labels against the PCA dataset
check = growth[["tray_id", "treatment"]].merge(
    pca[["tray_id", "treatment"]],
    on="tray_id",
    suffixes=("_growth", "_pca"),
    validate="one_to_one"
)

if not (check["treatment_growth"] == check["treatment_pca"]).all():
    raise ValueError("Treatment assignments disagree between datasets.")

pcs = ["PC1", "PC2", "PC3"]

required = [
    "tray_id", "block_id", "treatment",
    "mean_growth_mm", *pcs
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

if len(df) != 32:
    raise ValueError(f"Expected 32 trays, found {len(df)}.")

df.to_csv(OUT / "merged_environment_growth.csv", index=False)

print("\nMerged dataset:", df.shape)
print("\nDescriptive correlations:")
print(df[pcs + ["mean_growth_mm"]].corr().round(3))

results = []

# Individual PC models
for pc in pcs:
    formula = (
        f"mean_growth_mm ~ {pc} "
        "+ C(treatment) + C(block_id)"
    )

    model = smf.ols(formula, data=df).fit(cov_type="HC3")
    ci = model.conf_int().loc[pc]

    results.append({
        "model": f"{pc}_individual",
        "predictor": pc,
        "coefficient_mm": model.params[pc],
        "robust_se": model.bse[pc],
        "p_value": model.pvalues[pc],
        "ci_lower": ci.iloc[0],
        "ci_upper": ci.iloc[1],
        "r_squared": model.rsquared,
        "n": int(model.nobs)
    })

    print(f"\n{pc} adjusted association")
    print(model.summary())

# Joint PC model
formula = (
    "mean_growth_mm ~ PC1 + PC2 + PC3 "
    "+ C(treatment) + C(block_id)"
)

joint = smf.ols(formula, data=df).fit(cov_type="HC3")

for pc in pcs:
    ci = joint.conf_int().loc[pc]

    results.append({
        "model": "joint_PCs",
        "predictor": pc,
        "coefficient_mm": joint.params[pc],
        "robust_se": joint.bse[pc],
        "p_value": joint.pvalues[pc],
        "ci_lower": ci.iloc[0],
        "ci_upper": ci.iloc[1],
        "r_squared": joint.rsquared,
        "n": int(joint.nobs)
    })

print("\nJoint environmental PC model")
print(joint.summary())

pd.DataFrame(results).to_csv(
    OUT / "environment_growth_associations.csv",
    index=False
)

with open(OUT / "joint_model_summary.txt", "w") as f:
    f.write(joint.summary().as_text())

print("\nSaved results to:", OUT)
