# Predictive Multiplicity in Hyperparameter Tuning: A Benchmark Study on Tabular Data

Code and summary results for the paper

> Mustafa Cavus. *Predictive Multiplicity in Hyperparameter Tuning: A Benchmark Study on Tabular Data.*

The study measures how far individual predictions move away from those of the default configuration (discrepancy) when hyperparameters are tuned (tunability). It covers six learners (Elastic Net, Decision Tree, kNN, SVM, Random Forests, XGBoost) on binary classification datasets from OpenML-CC18 and regression datasets from OpenML-CTR23.

## Repository structure

| Folder | Content |
| :--- | :--- |
| `experiments/` | Benchmark experiments: dataset download, grid evaluation with 10-fold cross-validation (`mlr3`), per-learner run scripts, summary metrics. |
| `scripts/` | Analysis scripts that produce the tables and figures of the paper (see [`scripts/README.md`](scripts/README.md) for the full pipeline and the mapping to tables and figures). |
| `data/results/summary_metrics/` | Summary metrics computed from the raw benchmark outputs. |
| `intermediate/` | Intermediate results of the regression analyses (model-level discrepancy, tolerance sensitivity). |
| `output/` | Tables and figures written by the analysis scripts (dataset meta-features included). |

The raw benchmark outputs (one CSV per learner, task and dataset with the predictions of every configuration) are several GB in size and are not stored in this repository.

## Reproduction

1. Download the datasets and run the benchmark experiments with the scripts in `experiments/` (run from the repository root).
2. Run the analysis scripts from `scripts/` in the order given in `scripts/README.md`. Paths are set in `scripts/00_config.R` and can be overridden:

```sh
cd scripts
PM_RESULTS_DIR=/path/to/results PM_DATASETS_DIR=/path/to/datasets Rscript 09c_compute_regr_model_discrepancy_eps10.R
```

## Software

R (>= 4.4) with `mlr3`, `mlr3pipelines`, `glmnet`, `rpart`, `kknn`, `e1071`, `ranger`, `xgboost`, `data.table`, `ggplot2`, `mgcv`, `biscale`, `patchwork`, `DALEX`; Python 3 with `pandas` and `numpy` for `scripts/09a_recompute_regr_nrmse.py`.

## License

The code is released under the [MIT License](LICENSE).
