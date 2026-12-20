from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


DATA = Path("seedling_simulated_data")
OUT = Path("seedling_simulated_outputs/environmental_pca")
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

env = pd.read_csv(DATA / "environment_manual_template.csv")
logger = pd.read_csv(DATA / "logger_data_template.csv")
allocation = pd.read_csv(DATA / "allocation.csv")

# --------------------------------------------------
# 1. Validate expected structure
# --------------------------------------------------

assert len(allocation) == 32
assert allocation["tray_id"].nunique() == 32
assert allocation["block_id"].nunique() == 8

assert len(env) == 2112
assert len(logger) == 7216

print("\nENVIRONMENTAL DATA AUDIT")
print("=" * 60)

print("\nManual measurement missingness:")
print(env.isna().sum())

print("\nLogger measurement missingness:")
print(logger.isna().sum())

print("\nLogger paired missingness:")
print(
    logger[["temperature_c", "relative_humidity_pct"]]
    .isna()
    .value_counts()
)

# --------------------------------------------------
# 2. Construct tray-level environmental features
# --------------------------------------------------

tray_features = allocation[
    ["block_id", "tray_id", "treatment"]
].drop_duplicates().set_index("tray_id")

# PPFD means at each scheduled timepoint
ppfd = (
    env.groupby(["tray_id", "timepoint"])["ppfd_umol_m2_s"]
    .mean()
    .unstack()
)

ppfd = ppfd.rename(columns={
    "09:00": "ppfd_mean_0900",
    "12:00": "ppfd_mean_1200",
    "15:00": "ppfd_mean_1500"
})

# Soil moisture: scheduled at 09:00
moisture = (
    env.groupby("tray_id")["soil_moisture"]
    .agg(["mean", "std"])
    .rename(columns={
        "mean": "soil_moisture_mean",
        "std": "soil_moisture_sd"
    })
)

# Soil temperature: scheduled at 12:00
soil_temp = (
    env.groupby("tray_id")["soil_temperature_c"]
    .agg(["mean", "std"])
    .rename(columns={
        "mean": "soil_temperature_mean",
        "std": "soil_temperature_sd"
    })
)

features = tray_features.join(ppfd).join(moisture).join(soil_temp)

# Preserve all raw feature values, including missing values.
features.reset_index().to_csv(
    OUT / "environmental_feature_matrix.csv",
    index=False
)

# --------------------------------------------------
# 3. Missingness report
# --------------------------------------------------

missingness = pd.DataFrame({
    "missing_count": features.isna().sum(),
    "missing_percent": features.isna().mean() * 100
})

missingness.to_csv(
    OUT / "environmental_feature_missingness.csv"
)

print("\nTRAY-LEVEL FEATURE MATRIX")
print("=" * 60)
print(features.describe().T)

print("\nFeature missingness:")
print(missingness)

# --------------------------------------------------
# 4. Primary PCA: five environmental mean features
# --------------------------------------------------

pca_columns = [
    "ppfd_mean_0900",
    "ppfd_mean_1200",
    "ppfd_mean_1500",
    "soil_moisture_mean",
    "soil_temperature_mean"
]

X = features[pca_columns].copy()

# Median imputation for the small number of actual
# missing values. Structural blanks were excluded above.
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

pca = PCA()
scores_array = pca.fit_transform(X_scaled)

# Explained variance
variance = pd.DataFrame({
    "component": [
        f"PC{i+1}" for i in range(len(pca_columns))
    ],
    "explained_variance_ratio": pca.explained_variance_ratio_,
    "cumulative_variance": np.cumsum(
        pca.explained_variance_ratio_
    )
})

variance.to_csv(
    OUT / "pca_explained_variance.csv",
    index=False
)

# Loadings
loadings = pd.DataFrame(
    pca.components_.T,
    index=pca_columns,
    columns=[f"PC{i+1}" for i in range(len(pca_columns))]
)

loadings.to_csv(OUT / "pca_loadings.csv")

# Scores
scores = pd.DataFrame(
    scores_array,
    columns=[f"PC{i+1}" for i in range(len(pca_columns))]
)

scores.insert(0, "tray_id", features.index)
scores = scores.merge(
    allocation[["tray_id", "block_id", "treatment"]],
    on="tray_id",
    how="left"
)

scores.to_csv(OUT / "pca_scores.csv", index=False)

# --------------------------------------------------
# 5. Block-level logger summaries
# --------------------------------------------------

logger_summary = (
    logger.groupby("block_id")
    .agg(
        air_temperature_mean=("temperature_c", "mean"),
        air_temperature_sd=("temperature_c", "std"),
        relative_humidity_mean=("relative_humidity_pct", "mean"),
        relative_humidity_sd=("relative_humidity_pct", "std"),
        logger_records=("timestamp", "count")
    )
    .reset_index()
)

logger_summary.to_csv(
    OUT / "block_logger_summary.csv",
    index=False
)

# --------------------------------------------------
# 6. Figures
# --------------------------------------------------

# Scree plot
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(pca_columns) + 1),
    pca.explained_variance_ratio_,
    marker="o"
)
plt.xlabel("Principal component")
plt.ylabel("Explained variance ratio")
plt.title("Environmental PCA Scree Plot")
plt.xticks(range(1, len(pca_columns) + 1))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "pca_scree_plot.png", dpi=300)
plt.close()

# Cumulative explained variance
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(pca_columns) + 1),
    np.cumsum(pca.explained_variance_ratio_),
    marker="o"
)
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("Cumulative Explained Variance")
plt.xticks(range(1, len(pca_columns) + 1))
plt.ylim(0, 1.05)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "pca_cumulative_variance.png", dpi=300)
plt.close()

# PC1 vs PC2
plt.figure(figsize=(8, 6))
plt.scatter(scores["PC1"], scores["PC2"])

for _, row in scores.iterrows():
    plt.annotate(
        row["tray_id"],
        (row["PC1"], row["PC2"]),
        fontsize=7,
        alpha=0.7
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Tray-Level Environmental PCA Scores")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "pca_scores_pc1_pc2.png", dpi=300)
plt.close()

# Loading plot
plt.figure(figsize=(8, 6))

for feature in pca_columns:
    plt.arrow(
        0, 0,
        loadings.loc[feature, "PC1"],
        loadings.loc[feature, "PC2"],
        head_width=0.025,
        length_includes_head=True
    )
    plt.text(
        loadings.loc[feature, "PC1"] * 1.12,
        loadings.loc[feature, "PC2"] * 1.12,
        feature,
        fontsize=8
    )

plt.axhline(0, linewidth=0.7)
plt.axvline(0, linewidth=0.7)
plt.xlabel("PC1 loading")
plt.ylabel("PC2 loading")
plt.title("Environmental PCA Loading Plot")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "pca_loadings_pc1_pc2.png", dpi=300)
plt.close()

# --------------------------------------------------
# 7. Report
# --------------------------------------------------

print("\nPCA EXPLAINED VARIANCE")
print("=" * 60)
print(variance.to_string(index=False))

print("\nPCA LOADINGS")
print("=" * 60)
print(loadings.round(4).to_string())

print("\nBLOCK LOGGER SUMMARY")
print("=" * 60)
print(logger_summary.round(3).to_string(index=False))

print("\nCompleted environmental EDA and PCA.")
print(f"Outputs: {OUT.resolve()}")
