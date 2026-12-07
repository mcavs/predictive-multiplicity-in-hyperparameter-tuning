# Meta-surrogate corpus on the full configuration grid (no row sampling), shared by 04 and 07a.
# One row per configuration and dataset: normalised hyperparameters, dataset meta-features,
# target_tunability (performance change w.r.t. the default) and target_discrepancy (w.r.t. the default;
# classification: 0/1 disagreement, regression: tau = 0.05).
# Writes intermediate/surrogate_corpus_<learner>_<task>.rds.
source("00_config.R")
suppressPackageStartupMessages({ library(data.table); library(parallel) })

meta <- fread(file = file.path(LATEX_DIR, "dataset_metafeatures.csv"))
meta[, dataset_id := as.character(dataset_id)]
CHUNK <- 5000L

is_valid_file <- function(f) {
  if (file.info(f)$size < 1000) return(FALSE)
  !startsWith(readLines(f, n = 1, warn = FALSE), "#")
}
norm01 <- function(x) {
  rng <- range(x, na.rm = TRUE)
  if (rng[2] == rng[1]) return(rep(0.5, length(x)))
  (x - rng[1]) / (rng[2] - rng[1])
}
lg <- function(x) log10(pmax(x, 1e-4))

hp_features <- function(d, mname) {
  switch(mname,
    glmnet  = data.table(alpha = norm01(d$alpha), lambda = norm01(lg(d$lambda))),
    rpart   = data.table(cp = norm01(d$cp), maxdepth = norm01(d$maxdepth), minsplit = norm01(d$minsplit), minbucket = norm01(d$minbucket)),
    kknn    = data.table(k = norm01(d$k)),
    svm     = data.table(gamma = norm01(lg(d$gamma)), cost = norm01(lg(d$cost))),
    ranger  = data.table(num.trees = norm01(d$num.trees), min.node.size = norm01(log10(pmax(d$min.node.size, 1))),
                         sample.fraction = norm01(d$sample.fraction), mtry = norm01(d$mtry)),
    xgboost = data.table(eta = norm01(d$eta), subsample = norm01(d$subsample), max_depth = norm01(d$max_depth),
                         nrounds = norm01(d$nrounds), min_child_weight = norm01(d$min_child_weight),
                         lambda = norm01(lg(d$lambda)), alpha = norm01(lg(d$alpha))))
}

default_row <- function(d, mname) {
  r <- switch(mname,
    glmnet  = { x <- d[is_default == TRUE]; if (nrow(x) == 0) d[alpha == 1 & lambda == 0] else x },
    rpart   = { x <- d[is_default == TRUE]; if (nrow(x) == 0) d[cp == 0.1 & maxdepth == 30 & minbucket == 7 & minsplit == 20] else x },
    kknn    = { x <- d[is_default == TRUE]; if (nrow(x) == 0) d[k == 7] else x },
    svm     = { x <- d[is_default == TRUE]; if (nrow(x) == 0) d[cost == 1] else x },
    ranger  = if ("is_default" %in% names(d)) d[is_default == TRUE] else {
                x <- d[num.trees == 500 & min.node.size == 1 & sample.fraction == 1]
                if (nrow(x) == 0) d[num.trees == 500 & sample.fraction == 1] else x },
    xgboost = { x <- d[nrounds == 500 & eta == 0.3 & subsample == 1 & min_child_weight == 1 & lambda == 1 & alpha == 0]
                if (nrow(x) == 0 && "is_default" %in% names(d)) d[is_default == TRUE] else x })
  r[1]
}

# Discrepancy of every configuration w.r.t. the default, parsed in chunks
discrepancies <- function(preds, def_p, regression, y_range) {
  out <- numeric(length(preds))
  for (s in seq(1L, length(preds), by = CHUNK)) {
    idx <- s:min(length(preds), s + CHUNK - 1L)
    m <- as.matrix(fread(text = preds[idx], sep = ";", header = FALSE, fill = TRUE,
                         colClasses = if (regression) "numeric" else "character", na.strings = NULL))
    m <- m[, seq_len(min(ncol(m), length(def_p))), drop = FALSE]
    if (regression && !is.numeric(m)) m <- suppressWarnings(matrix(as.numeric(m), nrow(m)))   # e.g. "Inf"/"NaN" in divergent runs
    dp <- def_p[seq_len(ncol(m))]
    out[idx] <- if (regression) rowMeans(abs(sweep(m, 2, dp)) / y_range > 0.05, na.rm = TRUE)
                else rowMeans(sweep(m, 2, dp, `!=`), na.rm = TRUE)
  }
  out
}

process_file <- function(f, mname, task_type) {
  tryCatch({
    d <- fread(file = f, drop = "fold1_positive_prob")
    d_id <- if ("dataset_id" %in% names(d)) as.character(d$dataset_id[1]) else gsub(".*_([0-9]+)_res.*", "\\1", basename(f))
    tt <- task_type
    meta_row <- meta[dataset_id == d_id & task_type == tt]
    if (nrow(meta_row) == 0) return(NULL)
    def <- default_row(d, mname)
    if (nrow(def) == 0 || is.na(def$fold1_predictions)) return(NULL)
    preds <- d$fold1_predictions
    if (task_type == "classification") {
      discs <- discrepancies(preds, strsplit(def$fold1_predictions, ";")[[1]], FALSE, NA)
      delta <- d$perf_f1 - def$perf_f1
    } else {
      y_true <- as.numeric(strsplit(def$fold1_truth, ";")[[1]])
      y_range <- max(y_true) - min(y_true)
      if (is.na(y_range) || y_range == 0) return(NULL)
      discs <- discrepancies(preds, as.numeric(strsplit(def$fold1_predictions, ";")[[1]]), TRUE, y_range)
      def_score <- 1 - as.numeric(def$perf_rmse) / y_range
      delta <- (1 - pmin(pmax(as.numeric(d$perf_rmse), 0), 2 * y_range) / y_range) - def_score  # RMSE capped at 2 * y_range
    }
    cbind(hp_features(d, mname),
          data.table(dataset_id = d_id, log_n = meta_row$log_n[1], log_p = meta_row$log_p[1], log_n_p = meta_row$log_n_p[1],
                     prop_num = meta_row$prop_num[1], target_disp = meta_row$target_disp[1],
                     target_tunability = delta, target_discrepancy = discs))
  }, error = function(e) { message("skip ", basename(f), ": ", conditionMessage(e)); NULL })
}

for (tk in c("classification", "regression")) {
  for (md in c("glmnet", "rpart", "kknn", "svm", "ranger", "xgboost")) {
    out <- file.path(INTER_DIR, sprintf("surrogate_corpus_%s_%s.rds", md, tk))
    if (file.exists(out)) next
    prefix <- if (tk == "classification") "classif" else "regr"
    files <- list.files(file.path(RESULTS_DIR, md), pattern = paste0(prefix, ".*res"), full.names = TRUE)
    files <- files[vapply(files, is_valid_file, logical(1))]
    if (md == "glmnet" && tk == "regression") files <- files[!grepl("233214", files)]
    files <- files[!grepl("ranger_regr_359950_res10", files)]   # duplicate grid; res20 is used
    files <- files[order(-file.size(files))]
    dt <- rbindlist(mclapply(files, process_file, mname = md, task_type = tk,
                             mc.cores = as.integer(Sys.getenv("PM_CORES", "3")), mc.preschedule = FALSE))
    dt <- dt[!is.na(target_discrepancy) & !is.na(target_tunability)]
    saveRDS(dt, out)
    cat(sprintf("%s %s: %d rows, %d datasets\n", md, tk, nrow(dt), uniqueN(dt$dataset_id)))
  }
}
