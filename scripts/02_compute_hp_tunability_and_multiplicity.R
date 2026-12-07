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
    y_range = as.numeric(max(y, na.rm = TRUE) - min(y, na.rm = TRUE))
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

active_params_list = list(
  "glmnet" = c("lambda", "alpha"),
  "rpart" = c("cp", "maxdepth", "minbucket"),
  "kknn" = c("k"),
  "svm" = c("cost", "gamma"),
  "ranger" = c("min.node.size", "num.trees", "mtry", "sample.fraction"),
  "xgboost" = c("subsample", "eta", "nrounds", "alpha", "min_child_weight", "lambda")
)

learners = c("glmnet", "rpart", "kknn", "svm", "ranger", "xgboost")
hp_tun_list = list()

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
    if (!("perf_rmse" %in% names(dt))) next
    
    p_meta = if (!is.null(dataset_meta[[ds_id]])) dataset_meta[[ds_id]]$p else 10
    n_meta = if (!is.null(dataset_meta[[ds_id]])) dataset_meta[[ds_id]]$n else 1000
    y_range = if (!is.null(dataset_meta[[ds_id]])) as.numeric(dataset_meta[[ds_id]]$y_range) else NA_real_
    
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
    def_rmse = as.numeric(def_row$perf_rmse)
    def_r2   = as.numeric(def_row$perf_r2)
    if (is.na(def_rmse)) next
    
    # Calculate y_range
    if (is.na(y_range) || y_range == 0) {
      if ("fold1_truth" %in% names(def_row)) {
        t_vals = as.numeric(strsplit(as.character(def_row$fold1_truth), ";", fixed = TRUE)[[1]])
        y_range = max(t_vals, na.rm = TRUE) - min(t_vals, na.rm = TRUE)
      }
    }
    if (is.na(y_range) || y_range == 0) y_range = 1.0
    
    def_nrmse = def_rmse / y_range
    
    valid_dt = dt[!is.na(perf_rmse)]
    valid_dt[, perf_rmse := as.numeric(perf_rmse)]
    valid_dt[, perf_r2 := as.numeric(perf_r2)]
    
    target_params = active_params_list[[l]]
    param_names = names(defs)
    param_names = intersect(param_names, names(dt))
    
    for (hp in target_params) {
      if (!(hp %in% names(dt))) next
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
        best_rmse_hp = min(valid_dt$perf_rmse[idx_hp], na.rm = TRUE)
        best_r2_hp   = max(valid_dt$perf_r2[idx_hp], na.rm = TRUE)
        best_nrmse_hp = best_rmse_hp / y_range
        
        tunability_nrmse = max(0, def_nrmse - best_nrmse_hp)
        tunability_r2    = max(0, best_r2_hp - def_r2)
        
        hp_tun_list[[length(hp_tun_list) + 1]] = data.table(
          learner          = l,
          dataset_id       = ds_id,
          hyperparameter   = hp,
          def_nrmse        = def_nrmse,
          best_nrmse_hp    = best_nrmse_hp,
          tunability_nrmse = tunability_nrmse,
          tunability_r2    = tunability_r2
        )
      }
    }
  }
}

dt_hp_tun = rbindlist(hp_tun_list)
cat("Computed rows of regr hp tunability:", nrow(dt_hp_tun), "\n")
fwrite(dt_hp_tun, file.path(INTER_DIR, "regr_hp_tunability.csv"))

# Aggregate
agg_tun = dt_hp_tun[, .(
  mean_tun_nrmse = mean(tunability_nrmse, na.rm = TRUE),
  sd_tun_nrmse   = sd(tunability_nrmse, na.rm = TRUE),
  mean_tun_r2    = mean(tunability_r2, na.rm = TRUE),
  sd_tun_r2      = sd(tunability_r2, na.rm = TRUE),
  n              = .N
), by = .(learner, hyperparameter)]

print(agg_tun[order(learner, -mean_tun_nrmse)])
