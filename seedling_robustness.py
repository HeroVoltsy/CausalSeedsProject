from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from statsmodels.stats.outliers_influence import OLSInfluence

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

DATA_PATH = Path("seedling_pilot_data.csv")
OUT = Path("robustness_outputs")
OUT.mkdir(exist_ok=True)

SEED = 42
N_ICC_BOOT = 500

np.random.seed(SEED)

df = pd.read_csv(DATA_PATH)

# Repair known malformed shelf values if necessary.
df.loc[
    df["seedling_id"].isin(["S047", "S048"]) &
    df["shelf"].isna(),
    "shelf"
] = "Upper"

df["growth_mm"] = (
    pd.to_numeric(df["height_day7_mm"], errors="coerce")
    - pd.to_numeric(df["height_day0_mm"], errors="coerce")
)

d = df.dropna(
    subset=[
        "growth_mm",
        "height_day0_mm",
        "treatment",
        "shelf",
        "tray_id"
    ]
).copy()

FORMULA = (
    "growth_mm ~ height_day0_mm "
    "+ C(treatment) + C(shelf)"
)

TREATMENT_TERM = "C(treatment)[T.Water]"

# ------------------------------------------------------------
# 1. Influence sensitivity
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("1. INFLUENCE SENSITIVITY")
print("=" * 65)

base = smf.ols(FORMULA, data=d).fit()
influence = OLSInfluence(base)

d["cooks_distance"] = influence.cooks_distance[0]

candidate_ids = ["S017", "S029"]

scenarios = {
    "Full sample": d.copy(),
    "Exclude S017": d[d["seedling_id"] != "S017"].copy(),
    "Exclude S029": d[d["seedling_id"] != "S029"].copy(),
    "Exclude both": d[
        ~d["seedling_id"].isin(candidate_ids)
    ].copy()
}

influence_results = []

for label, subset in scenarios.items():
    model = smf.ols(FORMULA, data=subset).fit()

    influence_results.append({
        "scenario": label,
        "n": len(subset),
        "treatment_coef": model.params[TREATMENT_TERM],
        "treatment_se": model.bse[TREATMENT_TERM],
        "treatment_p": model.pvalues[TREATMENT_TERM],
        "r_squared": model.rsquared
    })

influence_table = pd.DataFrame(influence_results)

print(influence_table.to_string(index=False))
influence_table.to_csv(
    OUT / "influence_sensitivity.csv",
    index=False
)

# ------------------------------------------------------------
# 2. Exact Rademacher wild cluster bootstrap-t
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("2. WILD CLUSTER BOOTSTRAP-T")
print("=" * 65)

# Restricted model under H0: treatment coefficient = 0.
restricted = smf.ols(
    "growth_mm ~ height_day0_mm + C(shelf)",
    data=d
).fit()

unrestricted = smf.ols(FORMULA, data=d).fit()

observed_cluster = unrestricted.get_robustcov_results(
    cov_type="cluster",
    groups=d["tray_id"],
    use_correction=True,
    df_correction=True
)

term_idx = unrestricted.model.exog_names.index(TREATMENT_TERM)

t_observed = (
    observed_cluster.params[term_idx]
    / observed_cluster.bse[term_idx]
)

fitted_null = np.asarray(restricted.fittedvalues)
resid_null = np.asarray(restricted.resid)

tray_codes, tray_labels = pd.factorize(d["tray_id"])
n_clusters = len(tray_labels)

if n_clusters > 15:
    raise ValueError(
        "Exact enumeration is configured for at most 15 clusters."
    )

bootstrap_t = []

# Enumerate all 2^12 cluster-level sign assignments.
for signs in product([-1.0, 1.0], repeat=n_clusters):
    signs = np.asarray(signs)

    y_star = (
        fitted_null
        + resid_null * signs[tray_codes]
    )

    boot_data = d.copy()
    boot_data["growth_boot"] = y_star

    boot_model = smf.ols(
        "growth_boot ~ height_day0_mm "
        "+ C(treatment) + C(shelf)",
        data=boot_data
    ).fit()

    boot_cluster = boot_model.get_robustcov_results(
        cov_type="cluster",
        groups=boot_data["tray_id"],
        use_correction=True,
        df_correction=True
    )

    t_star = (
        boot_cluster.params[term_idx]
        / boot_cluster.bse[term_idx]
    )

    if np.isfinite(t_star):
        bootstrap_t.append(t_star)

bootstrap_t = np.asarray(bootstrap_t)

# Two-sided bootstrap p-value with finite-sample adjustment.
wild_p = (
    1 + np.sum(np.abs(bootstrap_t) >= abs(t_observed))
) / (
    1 + len(bootstrap_t)
)

print(f"Number of clusters: {n_clusters}")
print(f"Bootstrap replications: {len(bootstrap_t)}")
print(f"Observed clustered t-statistic: {t_observed:.4f}")
print(f"Wild cluster bootstrap p-value: {wild_p:.5f}")

pd.DataFrame({
    "bootstrap_t": bootstrap_t
}).to_csv(
    OUT / "wild_cluster_bootstrap_distribution.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Tray-level cluster bootstrap for ICC
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("3. ICC CLUSTER BOOTSTRAP")
print("=" * 65)

icc_formula = FORMULA

def fit_icc(data):
    model = smf.mixedlm(
        icc_formula,
        data=data,
        groups=data["bootstrap_tray"],
        re_formula="1"
    )

    result = model.fit(
        reml=True,
        method="lbfgs",
        maxiter=2000,
        disp=False
    )

    tray_var = float(result.cov_re.iloc[0, 0])
    residual_var = float(result.scale)

    denominator = tray_var + residual_var

    if denominator <= 0:
        return np.nan

    return tray_var / denominator


# Original ICC estimate
original = d.copy()
original["bootstrap_tray"] = original["tray_id"]

icc_point = fit_icc(original)

print(f"Original ICC: {icc_point:.4f}")

tray_ids = d["tray_id"].unique()
icc_bootstrap = []
failed = 0

for b in range(N_ICC_BOOT):

    sampled_trays = np.random.choice(
        tray_ids,
        size=len(tray_ids),
        replace=True
    )

    pieces = []

    for draw_id, tray_id in enumerate(sampled_trays):
        piece = d[d["tray_id"] == tray_id].copy()

        # Every sampled tray gets a new identity.
        # This matters when a tray is sampled more than once.
        piece["bootstrap_tray"] = f"draw_{draw_id}"

        pieces.append(piece)

    boot = pd.concat(pieces, ignore_index=True)

    try:
        value = fit_icc(boot)

        if np.isfinite(value):
            icc_bootstrap.append(value)
        else:
            failed += 1

    except Exception:
        failed += 1

icc_bootstrap = np.asarray(icc_bootstrap)

if len(icc_bootstrap) >= 100:
    lower, upper = np.quantile(
        icc_bootstrap,
        [0.025, 0.975]
    )

    print(f"Successful bootstrap fits: {len(icc_bootstrap)}")
    print(f"Failed bootstrap fits: {failed}")
    print(f"ICC point estimate: {icc_point:.4f}")
    print(f"Bootstrap 95% percentile interval: [{lower:.4f}, {upper:.4f}]")

    pd.DataFrame({
        "icc": icc_bootstrap
    }).to_csv(
        OUT / "icc_bootstrap_distribution.csv",
        index=False
    )

    pd.DataFrame([{
        "icc_point": icc_point,
        "ci_lower": lower,
        "ci_upper": upper,
        "successful_fits": len(icc_bootstrap),
        "failed_fits": failed
    }]).to_csv(
        OUT / "icc_bootstrap_summary.csv",
        index=False
    )

else:
    print(
        "Insufficient successful bootstrap fits. "
        "Do not report an ICC interval from this run."
    )

print("\n" + "=" * 65)
print("ROBUSTNESS CHECKS COMPLETE")
print(f"Results saved to: {OUT.resolve()}")
print("=" * 65)
