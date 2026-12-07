# Regression XGBoost: reference configuration, NRMSE, discrepancy (R^2 > -1 filter, all configurations).
# Recovered from the original analysis session (13-14 Nov 2026).
source("00_config.R")
library(data.table)

regr_rds <- list.files(file.path(DATASETS_DIR, "regression"), pattern = "[.]rds$", full.names = TRUE)
dataset_meta <- list()
for (f in regr_rds) {
  obj <- tryCatch(readRDS(f), error = function(e) NULL)
  if (!is.null(obj)) {
    ds_id <- as.character(obj$task$id)
    y <- obj$task$truth()
    y_range <- max(y, na.rm = TRUE) - min(y, na.rm = TRUE)
    dataset_meta[[ds_id]] <- list(y_range = y_range)
  }
}

xgb_files <- list.files(file.path(RESULTS_DIR, "xgboost"), pattern = "regr.*[.]csv$", full.names = TRUE)
xgb_files <- xgb_files[!grepl("summary", xgb_files)]

res_list <- list()

for (f in xgb_files) {
  bn <- basename(f)
  ds_id <- gsub(".*regr_([0-9]+).*", "\\1", bn)
  dt <- fread(f)
  
  # Canonical default
  def_match <- which(
    dt$nrounds == 500 & 
    abs(dt$eta - 0.3) < 1e-4 & 
    abs(dt$subsample - 1.0) < 1e-4 & 
    abs(dt$min_child_weight - 1.0) < 1e-4 & 
    abs(dt$lambda - 1.0) < 1e-4 & 
    abs(dt$alpha - 0.0) < 1e-4
  )
  if (length(def_match) == 0) next
  def_row <- dt[def_match[1]]
  def_preds <- as.numeric(strsplit(def_row$fold1_predictions, ";")[[1]])
  
  y_range <- if (!is.null(dataset_meta[[ds_id]])) dataset_meta[[ds_id]]$y_range else NA_real_
  if (is.na(y_range) || y_range == 0) {
    truth <- as.numeric(strsplit(def_row$fold1_truth, ";")[[1]])
    y_range <- max(truth) - min(truth)
  }
  
  dt[, perf_r2_num := as.numeric(perf_r2)]
  dt[, perf_rmse_num := as.numeric(perf_rmse)]
  
  best_r2 <- max(dt$perf_r2_num, na.rm=TRUE)
  best_rmse <- min(dt$perf_rmse_num, na.rm=TRUE)
  def_r2 <- as.numeric(def_row$perf_r2)
  def_rmse <- as.numeric(def_row$perf_rmse)
  
  def_nrmse <- def_rmse / y_range
  best_nrmse <- best_rmse / y_range
  tun_nrmse <- max(0, def_nrmse - best_nrmse)
  tun_r2 <- max(0, best_r2 - def_r2)
  
  valid_dt <- dt[!is.na(fold1_predictions) & fold1_predictions != "" & perf_r2_num > -1]
  
  sample_dt <- valid_dt   # all configurations, no sampling
  
  mults <- vapply(sample_dt$fold1_predictions, function(p_str) {
    p_vec <- as.numeric(strsplit(p_str, ";")[[1]])
    mean(abs(p_vec - def_preds) / y_range, na.rm = TRUE)
  }, numeric(1))
  
  discs <- vapply(sample_dt$fold1_predictions, function(p_str) {
    p_vec <- as.numeric(strsplit(p_str, ";")[[1]])
    mean((abs(p_vec - def_preds) / y_range) >= 0.05, na.rm = TRUE)
  }, numeric(1))
  
  max_mult <- max(mults, na.rm=TRUE)
  mean_mult <- mean(mults, na.rm=TRUE)
  max_disc <- max(discs, na.rm=TRUE)
  
  res_list[[length(res_list) + 1]] <- data.table(
    learner = "xgboost",
    dataset_id = as.integer(ds_id),
    multiplicity = max_mult,
    delta_discrepancy = max_disc,
    mean_multiplicity = mean_mult,
    default_rmse = def_rmse,
    best_rmse = best_rmse,
    default_r2 = def_r2,
    best_r2 = best_r2,
    tunability_r2 = tun_r2,
    n_inst = length(def_preds),
    multiplicity_clamped = min(1.0, max_mult),
    tunability_r2_clamped = min(1.0, tun_r2),
    y_range = y_range,
    default_nrmse = def_nrmse,
    best_nrmse = best_nrmse,
    tunability_nrmse = tun_nrmse
  )
}

xgb_dt <- rbindlist(res_list)
cat("Calculated for", nrow(xgb_dt), "XGBoost datasets.\n")

# Load existing /tmp/regr_model_discrepancy_nrmse.csv and replace xgboost
orig_dt <- fread(file = file.path(INTER_DIR, "regr_model_discrepancy_nrmse.csv"))
merged_dt <- rbind(orig_dt[learner != "xgboost"], xgb_dt, fill=TRUE)
fwrite(merged_dt, file.path(INTER_DIR, "regr_model_discrepancy_nrmse.csv"))
fwrite(merged_dt, file.path(RESULTS_DIR, "summary_metrics", "regr_model_discrepancy_clean.csv"))

cat("\n=== Updated Summary Metrics (regr_model_discrepancy_nrmse.csv) ===\n")
print(merged_dt[dataset_id != 233214, .(
  mean_def_nrmse = mean(default_nrmse),
  sd_def_nrmse = sd(default_nrmse),
  mean_tun_nrmse = mean(tunability_nrmse),
  sd_tun_nrmse = sd(tunability_nrmse),
  mean_mult = mean(multiplicity_clamped),
  sd_mult = sd(multiplicity_clamped),
  mean_disc = mean(delta_discrepancy),
  sd_disc = sd(delta_discrepancy)
), by = learner])
