# Regression model-level summaries on the full configuration grid (Table 7, Figure 2, Figure 5).
#   - tunability: best RMSE over ALL configurations of a dataset (no row truncation), normalised as in 09a/09b
#   - discrepancy: tau-discrepancy w.r.t. the default configuration, maximised over ALL configurations with R^2 > -1
#     (no configuration sampling), for tau in {0.01, 0.02, 0.05, 0.10, 0.15, 0.20}
#   - one result file per learner-dataset pair (ranger 359950: the res20 grid is used)
# Writes intermediate/regr_model_discrepancy_eps10.csv and intermediate/regr_sensitivity.csv.
source("00_config.R")
library(data.table)
library(parallel)

TAUS <- c(0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
CHUNK <- 5000L

regr_base <- fread(file = file.path(RESULTS_DIR, "summary_metrics", "regr_model_discrepancy_clean.csv"))  # output of 09a + 09b
regr_base <- unique(regr_base[dataset_id != 233214], by = c("learner", "dataset_id"))

default_index <- function(dt, l) {
  idx <- integer(0)
  if (l == "xgboost") {
    idx <- which(dt$nrounds == 500 & abs(dt$eta - 0.3) < 1e-4 & abs(dt$subsample - 1) < 1e-4 &
                 abs(dt$min_child_weight - 1) < 1e-4 & abs(dt$lambda - 1) < 1e-4 & abs(dt$alpha) < 1e-4)
  } else if (l == "ranger") {
    idx <- which(dt$num.trees == 500 & abs(dt$sample.fraction - 1) < 1e-4)
  } else if (l == "svm") {
    idx <- which(abs(dt$cost - 1) < 1e-4)
  } else if ("is_default" %in% names(dt)) {
    idx <- which(dt$is_default == TRUE)
  }
  if (length(idx) == 0) 1L else idx[1]
}

parse_preds <- function(x) as.matrix(fread(text = x, sep = ";", header = FALSE, fill = TRUE, colClasses = "numeric"))

process_file <- function(job) {
  l <- job$learner; f <- job$file; ds <- job$dataset_id
  base <- regr_base[learner == l & dataset_id == ds]
  if (nrow(base) == 0) return(NULL)
  dt <- tryCatch(fread(file = f, drop = c("fold1_truth", "fold1_positive_prob")), error = function(e) NULL)
  if (is.null(dt) || nrow(dt) == 0 || !("fold1_predictions" %in% names(dt))) return(NULL)

  def <- dt[default_index(dt, l)]
  if (is.na(def$fold1_predictions) || def$fold1_predictions == "") return(NULL)
  def_preds <- as.numeric(strsplit(def$fold1_predictions, ";")[[1]])
  n_inst <- length(def_preds)

  # Normalisation range: range of the observed target in the fold-1 test set (as for default_nrmse in 09a/09b)
  tr <- fread(file = f, nrows = 1, select = "fold1_truth")$fold1_truth
  tr <- as.numeric(strsplit(as.character(tr), ";")[[1]])
  y_range <- max(tr, na.rm = TRUE) - min(tr, na.rm = TRUE)
  if (is.na(y_range) || y_range == 0) y_range <- max(def_preds) - min(def_preds)
  if (is.na(y_range) || y_range == 0) y_range <- 1

  # Tunability: best RMSE over the full grid, normalised with the same y_range as default_nrmse (09a/09b)
  best_rmse <- min(as.numeric(dt$perf_rmse), na.rm = TRUE)
  best_nrmse <- best_rmse / base$y_range
  tun_nrmse <- max(0, base$default_nrmse - best_nrmse)

  # Discrepancy: all configurations with R^2 > -1
  preds <- dt[!is.na(fold1_predictions) & fold1_predictions != "" & as.numeric(perf_r2) > -1, fold1_predictions]
  rm(dt); gc(FALSE)
  disc <- rep(-Inf, length(TAUS))
  for (s in seq(1L, length(preds), by = CHUNK)) {
    m <- parse_preds(preds[s:min(length(preds), s + CHUNK - 1L)])
    if (ncol(m) != n_inst) {
      keep <- if (ncol(m) > n_inst) rowSums(!is.na(m[, (n_inst + 1):ncol(m), drop = FALSE])) == 0 else rep(FALSE, nrow(m))
      m <- m[keep, seq_len(n_inst), drop = FALSE]
      if (nrow(m) == 0) next
    }
    d <- abs(sweep(m, 2, def_preds)) / y_range
    for (k in seq_along(TAUS)) disc[k] <- max(disc[k], rowMeans(d >= TAUS[k], na.rm = TRUE), na.rm = TRUE)
  }
  data.table(learner = l, dataset_id = ds, default_nrmse = base$default_nrmse,
             tunability_nrmse = tun_nrmse, n_configs = length(preds), tau = TAUS, discrepancy = disc)
}

jobs <- list()
for (l in c("glmnet", "rpart", "kknn", "svm", "ranger", "xgboost")) {
  files <- list.files(file.path(RESULTS_DIR, l), pattern = "regr_[0-9]+.*[.]csv$", full.names = TRUE)
  files <- files[!grepl("summary", files) & !grepl("ranger_regr_359950_res10", files)]
  for (f in files) {
    ds <- as.integer(gsub(".*regr_([0-9]+).*", "\\1", basename(f)))
    if (ds != 233214) jobs[[length(jobs) + 1]] <- list(learner = l, file = f, dataset_id = ds, size = file.size(f))
  }
}
jobs <- jobs[order(-vapply(jobs, `[[`, numeric(1), "size"))]   # largest first for load balancing

res <- rbindlist(mclapply(jobs, process_file, mc.cores = as.integer(Sys.getenv("PM_CORES", "3")), mc.preschedule = FALSE))

eps10 <- res[tau == 0.10, .(learner, dataset_id, default_nrmse, tunability_nrmse, n_configs, discrepancy_eps10 = discrepancy)]
setorder(eps10, learner, dataset_id)
fwrite(eps10, file.path(INTER_DIR, "regr_model_discrepancy_eps10.csv"))

sens <- res[, .(learner, dataset_id, threshold = tau, delta_discrepancy = discrepancy)]
setorder(sens, learner, dataset_id, threshold)
fwrite(sens, file.path(INTER_DIR, "regr_sensitivity.csv"))

cat("=== Regression, tau = 0.10, full grid ===\n")
print(eps10[, .(n = .N,
  default_baseline = sprintf("\\valpm{%.3f}{%.3f}", mean(default_nrmse), sd(default_nrmse)),
  tunability = sprintf("\\valpm{%.3f}{%.3f}", mean(tunability_nrmse), sd(tunability_nrmse)),
  discrepancy = sprintf("\\valpm{%.3f}{%.3f}", mean(discrepancy_eps10), sd(discrepancy_eps10))), by = learner])
print(sens[, .(mean = round(mean(delta_discrepancy), 3), sd = round(sd(delta_discrepancy), 3)), by = .(learner, threshold)][order(learner, threshold)])
