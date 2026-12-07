# Hyperparameter-level discrepancy for several tolerance values tau (Figure 7).
# Recovered from the original analysis session (13-14 Nov 2026).
source("00_config.R")
library(data.table)

regr_rds = list.files(file.path(DATASETS_DIR, "regression"), pattern = "[.]rds$", full.names = TRUE)
dataset_meta = list()
for (f in regr_rds) {
  obj = tryCatch(readRDS(f), error = function(e) NULL)
  if (!is.null(obj)) {
    ds_id = as.character(obj$task$id)
    p = length(obj$task$feature_names)
    n = obj$task$nrow
    y = obj$task$truth()
    y_range = max(y, na.rm = TRUE) - min(y, na.rm = TRUE)
    dataset_meta[[ds_id]] = list(p = p, n = n, name = obj$task$id, y_range = y_range)
  }
}

get_regr_defaults = function(l, p = 10, n = 1000) {
  if (l == "glmnet") {
    list(alpha = 1, lambda = 0)
  } else if (l == "rpart") {
    list(cp = 0.1, maxdepth = 30, minbucket = 7, minsplit = 20)
  } else if (l == "kknn") {
    list(k = 7)
  } else if (l == "svm") {
    list(cost = 1, gamma = 1/p)
  } else if (l == "ranger") {
    list(num.trees = 500, sample.fraction = 1, mtry = max(1L, floor(p/3)), min.node.size = 5)
  } else if (l == "xgboost") {
    list(booster = "gbtree", nrounds = 500, eta = 0.3, subsample = 1, max_depth = 6, 
         min_child_weight = 1, colsample_bytree = 1, colsample_bylevel = 1, lambda = 1, alpha = 0)
  }
}

eps_levels = c(0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
learners = c("glmnet", "rpart", "kknn", "svm", "ranger", "xgboost")
hp_eps_list = list()

for (l in learners) {
  files = list.files(file.path(RESULTS_DIR, l), pattern = "regr.*[.]csv$", full.names = TRUE)
  files = files[!grepl("summary", files)]
  cat("Learner:", l, "Files:", length(files), "\n")
  
  for (f in files) {
    bn = basename(f)
    ds_id = gsub(".*regr_([0-9]+).*", "\\1", bn)
    if (ds_id == "233214") next
    
    dt = tryCatch(fread(f), error = function(e) NULL)
    if (is.null(dt) || nrow(dt) == 0) next
    if (!("fold1_predictions" %in% names(dt))) next
    
    p_meta = if (!is.null(dataset_meta[[ds_id]])) dataset_meta[[ds_id]]$p else 10
    n_meta = if (!is.null(dataset_meta[[ds_id]])) dataset_meta[[ds_id]]$n else 1000
    y_range = if (!is.null(dataset_meta[[ds_id]])) dataset_meta[[ds_id]]$y_range else NA_real_
    
    defs = get_regr_defaults(l, p = p_meta, n = n_meta)
    
    def_idx = integer(0)
    if ("is_default" %in% names(dt)) {
      def_idx = which(dt$is_default == TRUE)
    }
    if (length(def_idx) == 0) {
      if (l == "ranger") {
        def_idx = which(dt$num.trees == 500 & abs(dt$sample.fraction - 1) < 1e-4 & 
                        dt$mtry == defs$mtry & dt$min.node.size == defs$min.node.size)
        if (length(def_idx) == 0) def_idx = which(dt$num.trees == 500 & abs(dt$sample.fraction - 1) < 1e-4)
      } else if (l == "svm") {
        def_idx = which(abs(dt$cost - 1) < 1e-4 & abs(dt$gamma - defs$gamma) < 1e-4)
        if (length(def_idx) == 0) def_idx = which(abs(dt$cost - 1) < 1e-4)[1]
      } else if (l == "xgboost") {
        match_scores = rep(0, nrow(dt))
        if ("nrounds" %in% names(dt)) match_scores = match_scores + (abs(dt$nrounds - defs$nrounds) < 1e-4)
        if ("eta" %in% names(dt)) match_scores = match_scores + (abs(dt$eta - defs$eta) < 1e-4)
        if ("subsample" %in% names(dt)) match_scores = match_scores + (abs(dt$subsample - defs$subsample) < 1e-4)
        if ("alpha" %in% names(dt)) match_scores = match_scores + (abs(dt$alpha - defs$alpha) < 1e-4)
        if ("lambda" %in% names(dt)) match_scores = match_scores + (abs(dt$lambda - defs$lambda) < 1e-4)
        def_idx = which.max(match_scores)
      }
    }
    if (length(def_idx) == 0 || is.na(def_idx[1])) def_idx = 1
    else def_idx = def_idx[1]
    
    def_row = dt[def_idx]
    def_preds_str = def_row$fold1_predictions
    if (is.na(def_preds_str) || def_preds_str == "") next
    def_preds = as.numeric(strsplit(def_preds_str, ";", fixed = TRUE)[[1]])
    n_inst = length(def_preds)
    if (n_inst == 0) next
    
    if (is.na(y_range) || y_range == 0) {
      if ("fold1_truth" %in% names(def_row)) {
        t_vals = as.numeric(strsplit(def_row$fold1_truth, ";", fixed = TRUE)[[1]])
        y_range = max(t_vals, na.rm = TRUE) - min(t_vals, na.rm = TRUE)
      }
    }
    if (is.na(y_range) || y_range == 0) y_range = max(def_preds, na.rm = TRUE) - min(def_preds, na.rm = TRUE)
    if (is.na(y_range) || y_range == 0) y_range = 1.0
    
    valid_dt = dt[!is.na(fold1_predictions) & fold1_predictions != ""]
    
    param_names = names(defs)
    param_names = intersect(param_names, names(dt))
    
    for (hp in param_names) {
      other_hps = setdiff(param_names, hp)
      cond = rep(TRUE, nrow(valid_dt))
      for (ohp in other_hps) {
        ohp_def = if (ohp %in% names(def_row) && !is.na(def_row[[ohp]])) def_row[[ohp]] else defs[[ohp]]
        if (is.numeric(ohp_def)) {
          cond = cond & (abs(valid_dt[[ohp]] - ohp_def) < 1e-4)
        } else {
          cond = cond & (valid_dt[[ohp]] == ohp_def)
        }
      }
      idx_hp = which(cond)
      if (length(idx_hp) > 0) {
        hp_preds_list = valid_dt$fold1_predictions[idx_hp]
        
        # Calculate max discrepancy for each epsilon
        for (ep in eps_levels) {
          discs = vapply(hp_preds_list, function(p_str) {
            p_vec = as.numeric(strsplit(p_str, ";", fixed = TRUE)[[1]])
            if (length(p_vec) != n_inst) return(NA_real_)
            mean((abs(p_vec - def_preds) / y_range) >= ep, na.rm = TRUE)
          }, FUN.VALUE = numeric(1))
          
          max_disc = max(discs, na.rm = TRUE)
          if (!is.infinite(max_disc) && !is.na(max_disc)) {
            hp_eps_list[[length(hp_eps_list) + 1]] = data.table(
              learner        = l,
              dataset_id     = ds_id,
              hyperparameter = hp,
              epsilon        = ep,
              discrepancy    = max_disc
            )
          }
        }
      }
    }
  }
}

dt_res = rbindlist(hp_eps_list)
cat("Computed rows:", nrow(dt_res), "\n")
fwrite(dt_res, file.path(INTER_DIR, "regr_hp_epsilon_sensitivity.csv"))
