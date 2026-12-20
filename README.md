# CausalSeedsProject

**Candidate Reference:** DL26-0182
**Project Date:** December 2026
**Status:** Active research and methodological development

## Overview

CausalSeedsProject is a methodological research project examining the design, analysis, and evaluation of a hypothetical seedling-growth experiment.

The project is organized into two distinct workstreams:

1. **Part A — Original 7-Day Pilot:** A planning-oriented analysis of a small, fictional teaching dataset. Its primary purpose is to assess experimental design, data quality, potential sources of bias, and the limits of causal interpretation.
2. **Part B — Extended 21-Day Synthetic Study:** A methodological extension built around two proposed causal models. The models are evaluated using a simulation-based framework, including Monte Carlo experiments and supporting numerical-stability analyses.

The distinction is fundamental: Part A addresses the original pilot-planning task, while Part B investigates a more extensive causal modelling framework. The extended simulation does not replace the original pilot or provide empirical evidence of biological treatment efficacy.

---

# Part A — Original 7-Day Pilot

## Study design

The original pilot dataset represents a hypothetical experiment with:

| Design characteristic |        Specification |
| --------------------- | -------------------: |
| Observation period    |               7 days |
| Seedlings             |                   48 |
| Trays                 |                   12 |
| Seedlings per tray    |                    4 |
| Treatment groups      |                    2 |
| Trays per treatment   |                    6 |
| Shelves               | Lower, Middle, Upper |

The two treatment groups are Additive and Water.

The dataset contains baseline and Day 7 height measurements, together with tray, shelf, and treatment identifiers.

## Data audit and descriptive findings

The dataset contains 48 seedlings, of which 46 have complete paired baseline and Day 7 observations.

Two Day 7 measurements are missing. These observations are not treated as zero growth or assumed to represent seedling death.

Descriptive results:

| Measure                              | Additive |  Water |
| ------------------------------------ | -------: | -----: |
| Seedlings with complete observations |       23 |     23 |
| Mean baseline height (mm)            |   38.413 | 44.300 |
| Mean Day 7 height (mm)               |   48.470 | 51.635 |
| Mean observed growth (mm)            |   10.057 |  7.335 |
| SD of observed growth (mm)           |    1.421 |  1.588 |

The equal-weight mean of observed tray-level growth differences was:

**Additive − Water = 2.7208 mm**

The corresponding descriptive Welch interval was 0.9981 to 4.4436 mm. This interval describes uncertainty in the observed tray-level contrast; it is not a causal confidence interval.

## Important limitations

The original pilot has substantial design limitations:

- Treatment allocation was not randomized.
- The operator preferentially selected shorter-looking seedlings for the Additive group after observing starting heights.
- Baseline height differed between treatment groups.
- One operator knew treatment labels during Day 7 measurement.
- Light and temperature were not measured.
- The additive formulation and concentration were unspecified.
- Two Day 7 observations were missing.

Consequently, the observed difference cannot establish a causal treatment effect.

The 3 mm benchmark used in the planning work is an illustrative decision threshold, not an established biological threshold.

## Part A outputs

Figures and tables are generated under:

```text
reports/module1/
├── figures/
└── tables/
```

The analysis includes baseline distributions, tray-level growth, shelf-level comparisons, tray contrasts, and baseline-versus-growth diagnostics.

---

# Part B — Extended 21-Day Synthetic Study

## Research objective

Part B extends the experimental framework into a larger, fully synthetic study intended to investigate two proposed causal models for seedling growth.

The primary research contribution is the formulation and evaluation of these two models. Monte Carlo simulation provides the framework for assessing their behavior under controlled data-generating conditions.

The investigation is methodological rather than biological: it evaluates model behavior under specified assumptions, not real-world treatment efficacy.

## Extended experimental design

| Design characteristic |      Specification |
| --------------------- | -----------------: |
| Observation period    |    21 elapsed days |
| Blocks                |                  8 |
| Trays                 |                 32 |
| Seedlings             |                128 |
| Seedlings per tray    |                  4 |
| Simulation effects    | 0, 0.5, 1, 2, 3 mm |
| Missingness scenario  |               0.01 |
| Simulation seed       |           20261220 |

The synthetic observations are generated under controlled treatment-effect scenarios. This allows the analysis to examine model behavior when the underlying effect is known.

## Two proposed causal models

The extended study is organized around two proposed causal models.

Their specifications, assumptions, estimands, and identification conditions should be documented explicitly in the main research report. They should be compared as distinct causal approaches rather than conflated with different numerical optimizers used to fit a single model.

The comparison should address:

- The causal estimand targeted by each model.
- The assumptions required for identification.
- The treatment of baseline measurements.
- The handling of block and tray-level dependence.
- The consequences of missing observations.
- Estimation accuracy and uncertainty calibration.
- Robustness under alternative data-generating conditions.

The final model specifications should be taken from the implemented analysis code and corresponding methodological decisions.

## Monte Carlo evaluation

Monte Carlo experiments provide a controlled evaluation framework.

The simulation pipeline examines performance across multiple true treatment-effect scenarios, including the null condition.

Key evaluation criteria include:

| Criterion                    | Purpose                                          |
| ---------------------------- | ------------------------------------------------ |
| Bias                         | Measures systematic estimation error             |
| Empirical standard deviation | Measures sampling variability                    |
| Mean standard error          | Evaluates estimated uncertainty                  |
| RMSE                         | Measures overall estimation error                |
| Confidence interval coverage | Evaluates interval calibration                   |
| Type I error                 | Evaluates false-positive behavior under the null |
| Statistical power            | Evaluates detection under non-null effects       |
| Convergence                  | Evaluates numerical reliability                  |
| Missingness sensitivity      | Evaluates behavior under incomplete observations |

Simulation results must be interpreted conditionally on the data-generating process, design, assumptions, and estimation procedures used.

A favorable result under one simulated scenario does not establish general robustness.

---

# Supporting Methodological Analysis — Optimizer Validation

A separate numerical validation investigates two optimizers, L-BFGS and Powell, when fitting the same baseline-adjusted mixed-effects model.

This analysis is a supporting component of Part B. It is **not** the comparison of the two proposed causal models.

## Validation design

The optimizer validation evaluates 1,000 synthetic datasets for each of five true treatment-effect scenarios:

```text
0.0, 0.5, 1.0, 2.0, 3.0 mm
```

This produces 5,000 simulated datasets and paired optimizer comparisons.

## Principal findings

- Both optimizers successfully fitted all attempted datasets.
- Powell achieved a 100% formal convergence rate.
- L-BFGS convergence ranged from 93.3% to 96.1%.
- Paired parameter estimates were extremely close across optimizers.
- Mean absolute differences between paired estimates ranged from approximately 0.00026 to 0.00035 mm.
- Under the null scenario, rejection rates were approximately 7.1–7.3%, exceeding the nominal 5% level.
- Confidence interval coverage ranged from approximately 92.7% to 94.6%, below nominal 95% coverage.

These findings suggest that optimizer choice had little practical effect on point estimates in the tested simulation settings, while inferential calibration warrants further investigation.

The results are conditional on the simulated design and model specification. They should not be generalized beyond the evaluated conditions without additional validation.

## Optimizer validation outputs

```text
seedling_simulated_outputs/
└── optimizer_validation/
    ├── optimizer_failures.csv
    ├── optimizer_fit_summary.csv
    ├── optimizer_inference_summary.csv
    ├── optimizer_paired_estimates.csv
    ├── optimizer_paired_summary.csv
    ├── optimizer_validation_raw.csv
    └── optimizer_warning_summary.csv
```

Generated figures and LaTeX tables:

```text
reports/
└── extended/
    ├── figures/
    │   ├── fig01_fit_success.pdf
    │   ├── fig02_convergence.pdf
    │   ├── fig03_warning_boundary.pdf
    │   ├── fig04_bias.pdf
    │   ├── fig05_sd_vs_se.pdf
    │   ├── fig06_rejection_power.pdf
    │   ├── fig07_coverage.pdf
    │   ├── fig08_ci_width.pdf
    │   └── fig09_optimizer_agreement.pdf
    ├── tables/
    │   ├── table_fit.tex
    │   ├── table_inference.tex
    │   └── table_paired.tex
    ├── main.tex
    └── main.pdf
```

The optimizer validation report is a supporting methodological report. It should not be presented as the completed two-model causal comparison.

---

# Reproducibility

## Environment

The project uses Python for simulation, statistical analysis, and figure generation, with LaTeX for research reporting.

Core Python dependencies:

```bash
pip install numpy pandas matplotlib scipy statsmodels scikit-learn
```

Some scripts may require additional packages depending on the implemented models.

For LaTeX compilation on Ubuntu/WSL:

```bash
sudo apt update

sudo apt install -y \
    latexmk \
    texlive-latex-extra \
    texlive-fonts-recommended \
    texlive-science
```

## Generate optimizer validation figures and tables

From the project root:

```bash
python generate_optimizer_report.py
```

## Compile the optimizer validation report

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error \
    reports/extended/main.tex
```

The generated PDF is:

```text
reports/extended/main.pdf
```

---

# Scientific and Reporting Principles

The project follows several methodological principles:

1. **Synthetic data are not empirical evidence.** Simulated results demonstrate behavior under specified assumptions, not actual biological efficacy.
2. **Design precedes inference.** Allocation, clustering, missingness, measurement, and baseline imbalance must be considered before interpreting treatment contrasts.
3. **Causal models must be distinguished from estimation algorithms.** The two proposed causal models are the main methodological comparison; optimizer validation is a separate numerical analysis.
4. **Uncertainty must be evaluated, not merely reported.** Bias, standard errors, interval coverage, and Type I error are important alongside point estimates.
5. **Reproducibility is essential.** Simulation seeds, design specifications, model assumptions, analysis scripts, and generated outputs should be documented.
6. **Conclusions must remain within the evidence.** Findings from synthetic experiments should be described as conditional methodological results.

---

# Project Roadmap

- [x] Establish the original 7-day pilot analysis.
- [x] Audit the pilot dataset and document design limitations.
- [x] Generate Part A descriptive figures and tables.
- [x] Develop the extended 21-day synthetic experiment.
- [x] Implement Monte Carlo simulation infrastructure.
- [x] Conduct initial simulation validation.
- [x] Conduct 1,000-replicate-per-effect optimizer validation.
- [x] Generate optimizer validation figures and LaTeX tables.
- [x] Finalize and document both proposed causal model specifications.
- [x] Complete the direct two-model Monte Carlo comparison.
- [x] Evaluate model-specific bias, RMSE, coverage, Type I error, and power.
- [x] Conduct sensitivity analyses under alternative assumptions.
- [x] Integrate the two-model results into the main extended research report.
- [x] Finalize reproducibility documentation and research conclusions.

---

## Final Project Structure

```text
CausalSeedsProject/
│
├── generate_part_a.py
├── simulate_study.py
├── generate_optimizer_report.py
│
├── reports/
│   ├── module1/
│   │   ├── figures/
│   │   └── tables/
│   │
│   └── extended/
│       ├── figures/
│       ├── tables/
│       ├── main.tex
│       └── main.pdf
│
├── seedling_simulated_outputs/
│   └── optimizer_validation/
│
└── README.md
```

*The directory tree above summarizes the principal artifacts and may be extended as the two-model analysis develops.*

---

**Project reference:** DL26-0182

**Research scope:** Experimental design, causal modelling, simulation-based evaluation, mixed-effects modelling, numerical optimization, and statistical inference.

**Data status:** Synthetic teaching and simulation data. No real biological efficacy claims are made.
