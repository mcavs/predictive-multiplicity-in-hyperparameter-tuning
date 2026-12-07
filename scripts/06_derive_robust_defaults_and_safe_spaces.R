source("00_config.R")
library(data.table)
library(ranger)

base_dir <- RESULTS_DIR
meta_file <- file.path(LATEX_DIR, "dataset_metafeatures.csv")
meta <- fread(file = meta_file)
meta[, dataset_id := as.character(dataset_id)]

is_valid_file <- function(f) {
  if (file.info(f)$size < 1000) return(FALSE)
  first_line <- readLines(f, n = 1, warn = FALSE)
  if (startsWith(first_line, "#")) return(FALSE)
  return(TRUE)
}

norm01 <- function(x) {
  rng <- range(x, na.rm = TRUE)
  if (rng[2] == rng[1]) return(rep(0.5, length(x)))
  (x - rng[1]) / (rng[2] - rng[1])
}

build_corpus <- function(mname, task_type) {
  task_prefix <- if (task_type == "classification") "classif" else "regr"
  files <- list.files(file.path(base_dir, mname), pattern = paste0(task_prefix, ".*res"), full.names = TRUE)
  files <- files[sapply(files, is_valid_file)]
  if (mname == "glmnet" && task_type == "regression") files <- files[!grepl("233214", files)]
  
  rows_list <- list()
  for (f in files) {
    tryCatch({
      d <- fread(f)
      d_id <- if ("dataset_id" %in% names(d)) as.character(d$dataset_id[1]) else gsub(paste0(".*_(.*)_", mname, ".*"), "\\1", basename(f))
      meta_row <- meta[dataset_id == d_id & task_type == get("task_type", inherits = TRUE)]
      if (nrow(meta_row) == 0) next
      
      if (mname == "glmnet") {
        def_row <- d[is_default == TRUE]
        if (nrow(def_row) == 0) def_row <- d[alpha == 1 & lambda == 0]
        hp_dt <- data.table(
          raw_alpha = d$alpha, raw_lambda = d$lambda,
          hp_alpha = norm01(d$alpha), hp_lambda = norm01(log10(pmax(d$lambda, 1e-4)))
        )
      } else if (mname == "rpart") {
        def_row <- d[is_default == TRUE]
        if (nrow(def_row) == 0) def_row <- d[cp == 0.1 & maxdepth == 30 & minbucket == 7 & minsplit == 20]
        hp_dt <- data.table(
          raw_cp = d$cp, raw_maxdepth = d$maxdepth, raw_minsplit = d$minsplit, raw_minbucket = d$minbucket,
          hp_cp = norm01(d$cp), hp_maxdepth = norm01(d$maxdepth),
          hp_minsplit = norm01(d$minsplit), hp_minbucket = norm01(d$minbucket)
        )
      } else if (mname == "svm") {
        def_row <- d[is_default == TRUE]
        if (nrow(def_row) == 0) def_row <- d[cost == 1]
        hp_dt <- data.table(
          raw_cost = d$cost, raw_gamma = d$gamma,
          hp_gamma = norm01(log10(pmax(d$gamma, 1e-4))), hp_cost = norm01(log10(pmax(d$cost, 1e-4)))
        )
      } else if (mname == "ranger") {
        if ("is_default" %in% names(d)) {
          def_row <- d[is_default == TRUE]
        } else {
          def_row <- d[num.trees == 500 & min.node.size == 1 & sample.fraction == 1]
          if (nrow(def_row) == 0) def_row <- d[num.trees == 500 & sample.fraction == 1]
        }
        hp_dt <- data.table(
          raw_num_trees = d$num.trees, raw_min_node_size = d$min.node.size, raw_sample_fraction = d$sample.fraction, raw_mtry = d$mtry,
          hp_num_trees = norm01(d$num.trees), hp_min_node_size = norm01(log10(pmax(d$min.node.size, 1))),
          hp_sample_fraction = norm01(d$sample.fraction), hp_mtry = norm01(d$mtry)
        )
      } else if (mname == "xgboost") {
        def_row <- d[nrounds == 500 & eta == 0.3 & subsample == 1 & min_child_weight == 1 & lambda == 1 & alpha == 0]
        if (nrow(def_row) == 0 && "is_default" %in% names(d)) def_row <- d[is_default == TRUE]
        hp_dt <- data.table(
          raw_eta = d$eta, raw_subsample = d$subsample, raw_max_depth = d$max_depth, raw_nrounds = d$nrounds,
          hp_eta = norm01(d$eta), hp_subsample = norm01(d$subsample),
          hp_max_depth = norm01(d$max_depth), hp_nrounds = norm01(d$nrounds)
        )
      }
      if (nrow(def_row) == 0) next
      
      n_rows <- nrow(d)
      discs <- numeric(n_rows)
      
      if (task_type == "classification") {
        def_p <- strsplit(def_row$fold1_predictions[1], ";")[[1]]
        for (i in seq_len(n_rows)) {
          p_vec <- strsplit(d$fold1_predictions[i], ";")[[1]]
          discs[i] <- mean(def_p != p_vec)
        }
        def_score <- def_row$perf_f1[1]
        delta_score <- d$perf_f1 - def_score
      } else {
        def_p <- as.numeric(strsplit(def_row$fold1_predictions[1], ";")[[1]])
        y_true <- as.numeric(strsplit(def_row$fold1_truth[1], ";")[[1]])
        y_range <- max(y_true) - min(y_true)
        if (y_range == 0 || is.na(y_range)) next
        for (i in seq_len(n_rows)) {
          p_vec <- as.numeric(strsplit(d$fold1_predictions[i], ";")[[1]])
          discs[i] <- mean(abs(def_p - p_vec) / y_range > 0.10)  # tau = 0.10, as in the main text
        }
        def_score <- 1 - (as.numeric(def_row$perf_rmse[1]) / y_range)
        raw_rmse <- as.numeric(d$perf_rmse)
        cur_score <- 1 - (pmin(pmax(raw_rmse, 0), 2 * y_range) / y_range)
        delta_score <- cur_score - def_score
      }
      
      res_dt <- cbind(
        hp_dt,
        data.table(
          dataset_id = d_id,
          log_n = meta_row$log_n[1],
          log_p = meta_row$log_p[1],
          log_n_p = meta_row$log_n_p[1],
          prop_num = meta_row$prop_num[1],
          target_disp = meta_row$target_disp[1],
          target_tunability = delta_score,
          target_discrepancy = discs
        )
      )
      rows_list[[length(rows_list) + 1]] <- res_dt
    }, error = function(e) NULL)
  }
  all_dt <- rbindlist(rows_list)
  all_dt <- all_dt[!is.na(target_discrepancy) & !is.na(target_tunability)]
  return(all_dt)
}

# ------------------------------------------------------------------------------
# Multiplicity-aware defaults and safe ranges derived from META-SURROGATE models.
# 1. Fit Random Forest meta-surrogates (same specification as 04_run_surrogate_models.R)
#    for tunability and discrepancy on normalized hyperparameters + dataset meta-features.
# 2. Candidate configurations = observed configurations in normalized hyperparameter space.
# 3. For every candidate, predict tunability and discrepancy on every benchmark dataset
#    and average the predictions across datasets.
# 4. Select performance-optimal / robust defaults and safe ranges from these predicted means.
# Normalized values are mapped back to raw values per dataset and summarized by the median.
# ------------------------------------------------------------------------------
models <- c("glmnet", "rpart", "svm", "ranger", "xgboost")
tasks  <- c("classification", "regression")
beta <- 0.3
results_list <- list()

for (tk in tasks) {
  for (md in models) {
    cat(sprintf("Processing %s - %s...\n", tk, md))
    corpus <- build_corpus(md, tk)
    hp_cols  <- grep("^hp_", names(corpus), value = TRUE)
    raw_cols <- sub("^hp_", "raw_", hp_cols)
    meta_cols <- c("log_n", "log_p", "log_n_p", "prop_num", "target_disp")
    feat_cols <- c(hp_cols, meta_cols)

    # surrogate fit (same specification as script 04)
    set.seed(42)
    sub_dt <- corpus[corpus[, .I[sample(.N, min(.N, 600))], by = dataset_id]$V1]
    rf_t <- ranger(as.formula(paste("target_tunability ~", paste(feat_cols, collapse = "+"))),
                   data = sub_dt, num.trees = 150, num.threads = 8, seed = 1)
    rf_d <- ranger(as.formula(paste("target_discrepancy ~", paste(feat_cols, collapse = "+"))),
                   data = sub_dt, num.trees = 150, num.threads = 8, seed = 1)

    # candidate configurations in normalized space
    cand <- unique(round(corpus[, ..hp_cols], 2))
    cand[, cid := .I]
    ds_meta <- unique(corpus[, c("dataset_id", meta_cols), with = FALSE], by = "dataset_id")
    grid <- cand[, as.list(ds_meta), by = cid]
    grid <- merge(grid, cand, by = "cid")
    grid[, pred_tun  := predict(rf_t, data = grid)$predictions]
    grid[, pred_disc := predict(rf_d, data = grid)$predictions]
    agg <- grid[, .(mean_tun = mean(pred_tun), mean_disc = mean(pred_disc)), by = c("cid", hp_cols)]

    # map normalized values back to raw values (median across datasets)
    to_raw <- function(h, v) {
      r <- sub("^hp_", "raw_", h)
      median(sapply(split(corpus[, c("dataset_id", h, r), with = FALSE], by = "dataset_id"), function(x) {
        u <- x[, .(raw = mean(get(r))), by = h]
        if (nrow(u) < 2) return(u$raw[1])
        approx(u[[h]], u$raw, xout = v, rule = 2)$y
      }), na.rm = TRUE)
    }
    for (h in hp_cols) {
      vals <- sort(unique(agg[[h]]))
      mp <- data.table(v = vals, raw = sapply(vals, function(v) to_raw(h, v)))
      agg[mp, (sub("^hp_", "raw_", h)) := i.raw, on = setNames("v", h)]
    }

    # 1. performance-optimal default
    opt_perf <- agg[order(-mean_tun)][1]
    # 2. multiplicity-aware default: max (mean_tun - beta * mean_disc) subject to mean_tun >= 0
    agg[, trade_off_score := mean_tun - beta * mean_disc]
    opt_robust <- agg[mean_tun >= 0][order(-trade_off_score)][1]
    if (nrow(opt_robust) == 0 || is.na(opt_robust$trade_off_score)) opt_robust <- agg[order(-trade_off_score)][1]
    # 3. safe ranges: configurations with mean_tun >= 0 and mean_disc <= max(0.08, Q1)
    safe_thresh <- max(0.08, quantile(agg$mean_disc, 0.25, na.rm = TRUE))
    safe_configs <- agg[mean_tun >= 0 & mean_disc <= safe_thresh]
    if (nrow(safe_configs) < 5) safe_configs <- agg[mean_tun >= 0 & mean_disc <= quantile(agg$mean_disc, 0.4, na.rm = TRUE)]
    # Compute safe ranges for each parameter
    safe_ranges <- sapply(raw_cols, function(col) {
      vals <- safe_configs[[col]]
      if (is.null(vals) || length(vals) == 0) return("N/A")
      q_low <- quantile(vals, 0.10, na.rm = TRUE)
      q_high <- quantile(vals, 0.90, na.rm = TRUE)
      if (q_high > 100) {
        sprintf("[%d, %d]", round(q_low), round(q_high))
      } else if (q_high > 1) {
        sprintf("[%.1f, %.1f]", q_low, q_high)
      } else {
        sprintf("[%.3f, %.3f]", q_low, q_high)
      }
    })
    
    # Format robust config string
    robust_cfg_str <- paste(sapply(raw_cols, function(col) {
      val <- opt_robust[[col]]
      pname <- gsub("^raw_", "", col)
      if (is.na(val)) return("")
      if (val >= 100) sprintf("%s=%d", pname, round(val))
      else if (val >= 1) sprintf("%s=%.2f", pname, val)
      else sprintf("%s=%.3f", pname, val)
    }), collapse = ", ")
    
    safe_range_str <- paste(paste(gsub("^raw_", "", raw_cols), safe_ranges, sep = ": "), collapse = "; ")
    
    results_list[[length(results_list) + 1]] <- data.table(
      Task = ifelse(tk == "classification", "Classification", "Regression"),
      Algorithm = md,
      Perf_Tun = opt_perf$mean_tun,
      Perf_Disc = opt_perf$mean_disc,
      Robust_Config = robust_cfg_str,
      Robust_Tun = opt_robust$mean_tun,
      Robust_Disc = opt_robust$mean_disc,
      Safe_Threshold = safe_thresh,
      N_Safe = nrow(safe_configs), N_Candidates = nrow(agg),
      Safe_Ranges = safe_range_str
    )
  }
}

res_table <- rbindlist(results_list)
print(res_table)
fwrite(res_table, file.path(LATEX_DIR, "table4_robust_defaults.csv"))
