from pathlib import Path

path = Path("monte_carlo_validation.py")
source = path.read_text(encoding="utf-8")


def replace_section(source, start, end, replacement):
    i = source.index(start)
    j = source.index(end, i)
    return source[:i] + replacement.rstrip() + "\n\n\n" + source[j:]


fitting = r'''
def prepare_analysis_data(data):
    """
    Apply one consistent complete-case rule before fitting either model.

    A seedling must have an observed Day 21 endpoint and Day 0 baseline.
    The same rows are used for both estimators.
    """
    required = [
        "height_day21_mm",
        "height_day0_mm",
        "treatment",
        "block_id",
        "tray_id"
    ]

    analysis = data.dropna(subset=required).copy()

    if analysis.empty:
        raise ValueError("No complete endpoint records available.")

    if analysis["treatment"].nunique() != 2:
        raise ValueError("Both treatment groups are required.")

    if set(analysis["treatment"].astype(str)) != {"Additive", "Water"}:
        raise ValueError("Unexpected treatment labels.")

    # Explicit reference ensures the fitted coefficient is Water - Additive.
    analysis["treatment"] = pd.Categorical(
        analysis["treatment"],
        categories=["Additive", "Water"]
    )

    analysis["baseline_centered"] = (
        analysis["height_day0_mm"]
        - analysis["height_day0_mm"].mean()
    )

    if analysis["baseline_centered"].isna().any():
        raise ValueError("Missing baseline values remain after filtering.")

    return analysis


def convert_contrast(estimate, lower, upper):
    """
    Convert Water - Additive to Additive - Water.
    Negating a contrast reverses its confidence interval endpoints.
    """
    return {
        "estimate": -float(estimate),
        "lower": -float(upper),
        "upper": -float(lower)
    }


def fit_mixed(data):
    analysis = prepare_analysis_data(data)

    term = 'C(treatment, Treatment(reference="Additive"))[T.Water]'

    model = smf.mixedlm(
        'height_day21_mm ~ C(treatment, Treatment(reference="Additive")) '
        '+ baseline_centered',
        data=analysis,
        groups=analysis["block_id"],
        re_formula="1",
        vc_formula={"tray": "0 + C(tray_id)"}
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        fit = model.fit(
            reml=True,
            method="lbfgs",
            maxiter=500,
            disp=False
        )

    ci = fit.conf_int().loc[term]
    contrast = convert_contrast(
        fit.params[term],
        ci.iloc[0],
        ci.iloc[1]
    )

    return {
        **contrast,
        "se": float(fit.bse[term]),
        "p": float(fit.pvalues[term]),
        "fit_success": True,
        "converged": bool(fit.converged),
        "n": len(analysis),
        "n_endpoint": len(data)
    }


def fit_block_fixed(data):
    analysis = prepare_analysis_data(data)

    term = 'C(treatment, Treatment(reference="Additive"))[T.Water]'

    fit = smf.ols(
        'height_day21_mm ~ C(treatment, Treatment(reference="Additive")) '
        '+ baseline_centered + C(block_id)',
        data=analysis
    ).fit(
        cov_type="cluster",
        cov_kwds={
            # Groups now come from the exact same filtered rows as the model.
            "groups": analysis["tray_id"],
            "use_correction": True
        }
    )

    ci = fit.conf_int().loc[term]
    contrast = convert_contrast(
        fit.params[term],
        ci.iloc[0],
        ci.iloc[1]
    )

    return {
        **contrast,
        "se": float(fit.bse[term]),
        "p": float(fit.pvalues[term]),
        "fit_success": True,
        "converged": True,
        "n": len(analysis),
        "n_endpoint": len(data)
    }


def summarize(results, effects):
    rows = []

    for method in ["mixed", "block_fixed"]:
        for effect in effects:
            sub_all = results[
                (results["method"] == method)
                & (results["true_effect"] == effect)
            ]

            # A returned fit is not necessarily a converged fit.
            usable = sub_all[
                sub_all["fit_success"].fillna(False)
                & sub_all["converged"].fillna(False)
            ].copy()

            total = len(sub_all)
            fit_successes = int(
                sub_all["fit_success"].fillna(False).sum()
            )
            converged = len(usable)

            row = {
                "method": method,
                "true_effect_mm": effect,
                "total_replicates": total,
                "fit_successes": fit_successes,
                "converged_fits": converged,
                "fit_success_rate": (
                    fit_successes / total if total else np.nan
                ),
                "convergence_rate": (
                    converged / total if total else np.nan
                )
            }

            if usable.empty:
                rows.append(row)
                continue

            estimates = usable["estimate"].to_numpy()
            covered = (
                (usable["lower"] <= effect)
                & (usable["upper"] >= effect)
            )

            rejection = usable["p"] < 0.05

            row.update({
                "mean_estimate_mm": estimates.mean(),
                "bias_mm": estimates.mean() - effect,
                "empirical_sd_mm": estimates.std(ddof=1),
                "mean_se_mm": usable["se"].mean(),
                "rejection_rate": rejection.mean(),
                "ci_coverage": covered.mean(),
                "mean_ci_width_mm": (
                    usable["upper"] - usable["lower"]
                ).mean(),
                "mean_n_complete": usable["n"].mean(),
                "mean_n_endpoint": usable["n_endpoint"].mean()
            })

            rows.append(row)

    return pd.DataFrame(rows)
'''

source = replace_section(
    source,
    "def fit_mixed(data):",
    "def main():",
    fitting
)

main = r'''
def main():
    args = parse_args()

    if args.replicates < 2:
        raise ValueError("Use at least two replicates.")

    if not 0 <= args.growth_missing_rate < 1:
        raise ValueError("Missing rate must be in [0, 1).")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    allocation, registry = load_design(args.input_dir)

    print("=" * 72)
    print("MONTE CARLO VALIDATION")
    print("=" * 72)
    print(f"Replicates per effect: {args.replicates}")
    print(f"Effects: {args.effects}")
    print(f"Seed: {args.seed}")
    print(f"Missingness: {args.growth_missing_rate}")
    print(f"Trays: {len(allocation)}")
    print(f"Seedlings: {len(registry)}")
    print("=" * 72)

    records = []

    for effect_index, effect in enumerate(args.effects):
        for replicate in range(args.replicates):
            simulation_seed = (
                args.seed
                + effect_index * 10_000_000
                + replicate
            )

            data = simulate_one(
                allocation,
                registry,
                effect,
                simulation_seed,
                args.growth_missing_rate
            )

            for method, fitter in [
                ("mixed", fit_mixed),
                ("block_fixed", fit_block_fixed)
            ]:
                try:
                    fit = fitter(data)

                    records.append({
                        "true_effect": effect,
                        "replicate": replicate,
                        "seed": simulation_seed,
                        "method": method,
                        **fit,
                        "error": None
                    })

                except Exception as exc:
                    records.append({
                        "true_effect": effect,
                        "replicate": replicate,
                        "seed": simulation_seed,
                        "method": method,
                        "estimate": np.nan,
                        "se": np.nan,
                        "p": np.nan,
                        "lower": np.nan,
                        "upper": np.nan,
                        "fit_success": False,
                        "converged": False,
                        "n": 0,
                        "n_endpoint": len(data),
                        "error": str(exc)
                    })

            if (replicate + 1) % 25 == 0:
                print(
                    f"Effect {effect:.2f} mm: "
                    f"{replicate + 1}/{args.replicates} "
                    "replicates completed"
                )

    raw = pd.DataFrame(records)
    summary = summarize(raw, args.effects)

    raw.to_csv(output / "monte_carlo_raw_results.csv", index=False)
    summary.to_csv(output / "monte_carlo_summary.csv", index=False)

    print("\nMONTE CARLO SUMMARY")
    print(summary.to_string(index=False))

    print("\nFIT FAILURE COUNTS")
    print(
        raw.groupby(["method", "true_effect"])["fit_success"]
        .agg(["count", "sum", "mean"])
        .to_string()
    )

    failures = raw[~raw["fit_success"].fillna(False)]
    if not failures.empty:
        print("\nFIT ERRORS")
        print(
            failures[
                ["method", "true_effect", "replicate", "error"]
            ].to_string(index=False)
        )

    print("\nSaved outputs:")
    print(output / "monte_carlo_raw_results.csv")
    print(output / "monte_carlo_summary.csv")


if __name__ == "__main__":
    main()
'''

source = replace_section(
    source,
    "def main():",
    'if __name__ == "__main__":',
    main
)

path.write_text(source, encoding="utf-8")
print("Patched monte_carlo_validation.py")
