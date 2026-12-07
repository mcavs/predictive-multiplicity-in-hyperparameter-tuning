# Reproduction Scripts

R scripts that generate the tables, figures and surrogate analyses of the paper

> **Predictive Multiplicity in Hyperparameter Tuning: A Benchmark Study on Tabular Data**

## Setup

All scripts read their paths from `00_config.R` and must be run from this `scripts/` directory:

```sh
cd scripts
PM_RESULTS_DIR=/path/to/results PM_DATASETS_DIR=/path/to/datasets Rscript 03_generate_bivariate_heatmaps_gam.R
```

| Variable | Default | Content |
| :--- | :--- | :--- |
| `PM_RESULTS_DIR` | `../data/results` | Raw benchmark outputs: one CSV per learner, task and dataset (`<learner>/<learner>_<task>_<id>_res*.csv`), plus `summary_metrics/` |
| `PM_DATASETS_DIR` | `../data/datasets` | OpenML datasets stored as `.rds` (`classification/`, `regression/`) |

Outputs are written to `../output/` (`../latex/` if present) (tables, CSV summaries) and `../output/figures/` (figures). Intermediate files go to `../intermediate/`.

## Pipeline

| Script | Purpose and outputs | Paper element |
| :--- | :--- | :--- |
| `00_config.R` | Shared path configuration (sourced by every script). | – |
| `00_extract_metafeatures.R` | Extracts dataset meta-features ($\log_{10} n$, $\log_{10} p$, $\log_{10}(n/p)$, proportion of numeric features, target dispersion). Writes `latex/dataset_metafeatures.csv`. | Tables 4–5, Section 5.4 |
| `01_generate_overall_figures.R` | Model-level tunability versus discrepancy for all learners. Writes `fig1_tradeoff_unified.pdf`. | Figure 2 |
| `02_compute_hp_tunability_and_multiplicity.R` | Hyperparameter-level tunability and discrepancy for regression. | Table 1 |
| `02_generate_fig2_unified.R` | Hyperparameter-level tunability and discrepancy for all learners. Writes `fig2_hp_unified.pdf`. | Figure 3 |
| `03_generate_bivariate_heatmaps_gam.R` | Pairwise hyperparameter heatmaps; performance and discrepancy surfaces are smoothed with a 2D GAM and binned into $3\times3$ classes. Writes `fig3_joint_regr.pdf` and `fig3_joint_classif.pdf`. | Figures 4 and 6 |
| `04a_build_surrogate_corpus.R` | Meta-surrogate corpus on the full configuration grid (no row sampling), shared by `04`, `06` and `07a`. Writes `intermediate/surrogate_corpus_<learner>_<task>.rds`. | Table 8, Figures 8–9, Table 2 |
| `04_run_surrogate_models.R` | Random Forest meta-surrogates for tunability and discrepancy (5-fold CV) on the full corpus, permutation importance. Writes `surrogate_models_performance.csv`, `surrogate_feature_importance.csv`, `fig5_surrogate_importance.pdf`. | Table 8, Figure 8 |
| `04b_plot_surrogate_importance_appendix.R` | Appendix version of the importance decomposition. | Figure 8 |
| `05_generate_appendix_figures.R` | Hyperparameter-level sensitivity to the tolerance $\tau$. Writes `fig_appendix_hp_sensitivity.pdf`. | Figure 7 |
| `06_derive_robust_defaults_and_safe_spaces.R` | Multiplicity-aware defaults ($\beta = 0.3$) and safe tuning ranges. Writes `latex/table4_robust_defaults.csv`. | Table 2 |
| `07a_run_dalex_pfi.R` | DALEX permutation feature importance ($B = 10$) of the Random Forest meta-surrogates. Writes `latex/dalex_pfi_results.csv`. | Figure 9 |
| `07_plot_appendix_dalex_pfi.R` | DALEX permutation feature importance of the meta-surrogates. Writes `fig_appendix_dalex_pfi.pdf`. | Figure 9 |
| `09a_recompute_regr_nrmse.py` | NRMSE-based default performance and tunability for regression (input: `summary_metrics/regr_model_discrepancy_clean.csv` from `experiments/compute_regr_metrics.R`). | Table 7 |
| `09b_recompute_regr_xgboost.R` | XGBoost regression: reference configuration and NRMSE; updates `regr_model_discrepancy_clean.csv`. | Table 7 |
| `09c_compute_regr_model_discrepancy_eps10.R` | Regression model-level tunability (best RMSE over the full grid) and discrepancy for $\tau \in \{0.01, \dots, 0.20\}$ over all configurations with $R^2 > -1$ (no sampling). Writes `intermediate/regr_model_discrepancy_eps10.csv` and `intermediate/regr_sensitivity.csv`. | Table 7, Figures 2 and 5 |
| `10_compute_hp_epsilon_sensitivity.R` | Hyperparameter-level discrepancy for $\tau \in \{0.01, \dots, 0.20\}$. Writes `intermediate/regr_hp_epsilon_sensitivity.csv`. | Figure 7 |
| `12_plot_threshold_sensitivity.R` | Plots the model-level $\tau$ sensitivity. Writes `fig_appendix_threshold_sensitivity.pdf`. | Figure 5 |
| `08_generate_fig_intro_illustration.R` | Conceptual illustration of corrected and broken predictions. Writes `fig0_intro_illustration.pdf`. | Figure 1 |

## Run order

1. Benchmark experiments and summary metrics: `experiments/` (see the scripts there).
2. `00_extract_metafeatures.R` → `04a_build_surrogate_corpus.R`
3. Regression summaries: `09a` → `09b` → `09c` → `10`
4. Figures and tables: `01`, `02_*`, `03`, `04`, `04b`, `05`, `06`, `07a`, `07`, `08`, `12`

## Software

R (>= 4.4) with `data.table`, `dplyr`, `tidyr`, `ggplot2`, `scales`, `patchwork`, `cowplot`, `biscale`, `mgcv`, `ranger`, `ggalluvial`, `RColorBrewer`, `DALEX`.
Benchmark experiments were run with `mlr3`, `mlr3pipelines`, `glmnet`, `rpart`, `kknn`, `e1071`, `ranger` and `xgboost`.
