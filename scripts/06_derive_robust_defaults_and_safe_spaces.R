# Multiplicity-aware defaults and safe ranges (Table 2) from meta-surrogates fitted on the full corpus
# (04a_build_surrogate_corpus.R; regression discrepancy at tau = 0.05).
source("00_config.R")
library(data.table)
library(ranger)

base_dir <- RESULTS_DIR
meta_file <- file.path(LATEX_DIR, "dataset_metafeatures.csv")
meta <- fread(file = meta_file)
meta[, dataset_id := as.character(dataset_id)]

hp_sets <- list(glmnet = c("alpha", "lambda"), rpart = c("cp", "maxdepth", "minsplit", "minbucket"),
                svm = c("gamma", "cost"), ranger = c("num.trees", "min.node.size", "sample.fraction", "mtry"),
                xgboost = c("eta", "subsample", "max_depth", "nrounds"))
lg <- function(x) log10(pmax(x, 1e-4))
transforms <- list(lambda = lg, gamma = lg, cost = lg, min.node.size = function(x) log10(pmax(x, 1)))
norm01 <- function(x) {
  rng <- range(x, na.rm = TRUE)
  if (rng[2] == rng[1]) return(rep(0.5, length(x)))
  (x - rng[1]) / (rng[2] - rng[1])
}

# Full meta-surrogate corpus (04a_build_surrogate_corpus.R), no row sampling
build_corpus <- function(mname, task_type) {
  dt <- readRDS(file.path(INTER_DIR, sprintf("surrogate_corpus_%s_%s.rds", mname, task_type)))
  hps <- hp_sets[[mname]]
  dt <- dt[, c(hps, "dataset_id", "log_n", "log_p", "log_n_p", "prop_num", "target_disp",
               "target_tunability", "target_discrepancy"), with = FALSE]
  setnames(dt, hps, paste0("hp_", gsub("[.]", "_", hps)))
  dt
}

# Per-dataset map from normalised to raw hyperparameter values, read from the result files
build_rawmap <- function(mname, task_type) {
  prefix <- if (task_type == "classification") "classif" else "regr"
  files <- list.files(file.path(RESULTS_DIR, mname), pattern = paste0(prefix, ".*res"), full.names = TRUE)
  files <- files[file.info(files)$size >= 1000 & !grepl("ranger_regr_359950_res10", files)]
  if (mname == "glmnet" && task_type == "regression") files <- files[!grepl("233214", files)]
  hps <- hp_sets[[mname]]
  rbindlist(lapply(files, function(f) {
    d <- tryCatch(fread(file = f, select = c(hps, "dataset_id")), error = function(e) NULL)
    if (is.null(d) || !all(hps %in% names(d))) return(NULL)
    d_id <- if ("dataset_id" %in% names(d)) as.character(d$dataset_id[1]) else gsub(".*_([0-9]+)_res.*", "\\1", basename(f))
    rbindlist(lapply(hps, function(h) {
      x <- as.numeric(d[[h]]); tf <- transforms[[h]]
      unique(data.table(dataset_id = d_id, hp = paste0("hp_", gsub("[.]", "_", h)),
                        v = norm01(if (is.null(tf)) x else tf(x)), raw = x))
    }))
  }))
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
CLIP <- -0.05   # lower bound of the tunability target: large losses do not drag down the surrogate's predictions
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
    sub_dt <- corpus
    rawmap <- build_rawmap(md, tk)
    sub_dt[, target_tun_clip := pmax(target_tunability, CLIP)]
    rf_t <- ranger(as.formula(paste("target_tun_clip ~", paste(feat_cols, collapse = "+"))),
                   data = sub_dt, num.trees = 150, num.threads = as.integer(Sys.getenv("PM_THREADS", "8")), seed = 1)
    rf_d <- ranger(as.formula(paste("target_discrepancy ~", paste(feat_cols, collapse = "+"))),
                   data = sub_dt, num.trees = 150, num.threads = as.integer(Sys.getenv("PM_THREADS", "8")), seed = 1)

    # candidate configurations in normalized space
    # candidates: observed configurations (rounded) that occur in at least half of the datasets
    obs <- unique(cbind(round(corpus[, ..hp_cols], 2), ds = corpus$dataset_id))
    cand <- obs[, .(n_ds = uniqueN(ds)), by = hp_cols][n_ds >= uniqueN(corpus$dataset_id) / 2][, n_ds := NULL]
    cand[, cid := .I]
    ds_meta <- unique(corpus[, c("dataset_id", meta_cols), with = FALSE], by = "dataset_id")
    grid <- cand[, as.list(ds_meta), by = cid]
    grid <- merge(grid, cand, by = "cid")
    grid[, pred_tun  := predict(rf_t, data = grid)$predictions]
    grid[, pred_disc := predict(rf_d, data = grid)$predictions]
    agg <- grid[, .(mean_tun = mean(pred_tun), mean_disc = mean(pred_disc)), by = c("cid", hp_cols)]
    # observed mean performance change and discrepancy of every candidate (mean over the datasets in which it occurs)
    emp <- corpus[, c(lapply(.SD, round, 2), list(ds = dataset_id, t = target_tunability, dd = target_discrepancy)), .SDcols = hp_cols][
                  , .(t = mean(t), dd = mean(dd)), by = c(hp_cols, "ds")][, .(emp_tun = mean(t), emp_disc = mean(dd)), by = hp_cols]
    agg <- merge(agg, emp, by = hp_cols, all.x = TRUE)

    # map normalized values back to raw values (median across datasets)
    to_raw <- function(h, v) {
      median(sapply(split(rawmap[hp == h], by = "dataset_id"), function(x) {
        u <- x[, .(raw = mean(raw)), by = v][order(v)]
        if (nrow(u) < 2) return(u$raw[1])
        approx(u$v, u$raw, xout = v, rule = 2)$y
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
      Perf_Tun_Obs = opt_perf$emp_tun, Perf_Disc_Obs = opt_perf$emp_disc,
      Robust_Tun_Obs = opt_robust$emp_tun, Robust_Disc_Obs = opt_robust$emp_disc,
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
