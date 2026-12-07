# DALEX permutation feature importance of the meta-surrogates (Figure 9).
# Recovered from the original analysis session (13-14 Nov 2026).
source("00_config.R")
suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(ranger)
  library(DALEX)
  library(ggplot2)
})

base_dir <- RESULTS_DIR
meta_file <- file.path(LATEX_DIR, "dataset_metafeatures.csv")
meta <- fread(file = meta_file)
meta[, dataset_id := as.character(dataset_id)]

# Full corpus (all configurations, no row sampling), built by 04a_build_surrogate_corpus.R
build_corpus <- function(mname, task_type) {
  dt <- readRDS(file.path(INTER_DIR, sprintf("surrogate_corpus_%s_%s.rds", mname, task_type)))
  dt[, target_tunability := NULL]
  dt
}

models <- c("glmnet", "rpart", "kknn", "svm", "ranger", "xgboost")
tasks  <- c("classification", "regression")

model_names <- c(
  "glmnet" = "Elastic Net",
  "rpart" = "Decision Tree",
  "kknn" = "kNN",
  "svm" = "SVM",
  "ranger" = "Random Forests",
  "xgboost" = "XGBoost"
)

pfi_list <- list()

for (tk in tasks) {
  for (md in models) {
    cat(sprintf("Computing DALEX PFI for %s - %s...\n", toupper(md), toupper(tk)))
    dt_corpus <- build_corpus(md, tk)
    
    sub_dt <- dt_corpus   # all configurations, no sampling
    
    feat_cols <- setdiff(names(sub_dt), c("dataset_id", "target_discrepancy"))
    # Clean any NA columns if any
    feat_cols <- feat_cols[sapply(feat_cols, function(col) sum(!is.na(sub_dt[[col]])) > 0)]
    X <- as.data.frame(sub_dt[, ..feat_cols])
    y <- sub_dt$target_discrepancy
    
    rf_fit <- ranger(x = X, y = y, num.trees = 150, num.threads = as.integer(Sys.getenv("PM_THREADS", "8")), seed = 123)
    
    explainer <- explain(
      model = rf_fit,
      data = X,
      y = y,
      predict_function = function(m, d) predict(m, data = d)$predictions,
      label = model_names[md],
      verbose = FALSE
    )
    
    set.seed(123)
    pfi <- model_parts(explainer, type = "variable_importance", B = 10, N = NULL)   # N = NULL: all observations (DALEX default samples N = 1000)
    
    pfi_dt <- as.data.table(as.data.frame(pfi))
    # Aggregate over permutations
    pfi_agg <- pfi_dt[permutation > 0, .(mean_loss = mean(dropout_loss)), by = variable]
    full_loss <- pfi_dt[variable == "_full_model_" & permutation == 0, dropout_loss][1]
    
    pfi_clean <- pfi_agg[!variable %in% c("_full_model_", "_baseline_")]
    pfi_clean[, importance := pmax(0, mean_loss - full_loss)]
    pfi_clean[, model := model_names[md]]
    pfi_clean[, task := ifelse(tk == "classification", "Classification", "Regression")]
    
    meta_names <- c("log_n", "log_p", "log_n_p", "prop_num", "target_disp")
    pfi_clean[, feature_type := ifelse(variable %in% meta_names, "Dataset Meta-Feature", "Hyperparameter")]
    
    pfi_list[[paste(tk, md, sep = "_")]] <- pfi_clean[, .(task, model, variable, importance, feature_type)]
  }
}

all_pfi <- rbindlist(pfi_list)
fwrite(all_pfi, file.path(LATEX_DIR, "dalex_pfi_results.csv"))
cat("[OK] Saved dalex_pfi_results.csv successfully!\n")
