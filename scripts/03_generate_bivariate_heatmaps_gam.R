source("00_config.R")
library(data.table)
library(dplyr)
library(ggplot2)
library(biscale)
library(scales)
library(patchwork)
library(cowplot)
library(mgcv)

base_dir <- RESULTS_DIR
fig_dir <- FIG_DIR

is_valid_file <- function(f) {
  if (file.info(f)$size < 1000) return(FALSE)
  first_line <- readLines(f, n = 1, warn = FALSE)
  if (startsWith(first_line, "#")) return(FALSE)
  return(TRUE)
}

eta_rng_all <- NULL
sub_rng_all <- NULL

norm01 <- function(x) {
  rng <- range(x, na.rm = TRUE)
  if (rng[2] == rng[1]) return(rep(0.5, length(x)))
  (x - rng[1]) / (rng[2] - rng[1])
}

fit_gam_surface <- function(dt, grid_res = 100) {
  k_val <- min(20, nrow(dt) - 1)
  m_score <- gam(score ~ s(u, v, k = k_val), data = dt)
  m_disc  <- gam(disc  ~ s(u, v, k = k_val), data = dt)
  
  grid_u <- seq(0, 1, length.out = grid_res)
  grid_v <- seq(0, 1, length.out = grid_res)
  grid_df <- expand.grid(u = grid_u, v = grid_v)
  
  grid_df$pred_score <- as.numeric(predict(m_score, newdata = grid_df))
  grid_df$pred_disc  <- as.numeric(predict(m_disc,  newdata = grid_df))
  
  grid_df$norm_score <- as.numeric(rescale(grid_df$pred_score))
  grid_df$norm_disc  <- as.numeric(rescale(grid_df$pred_disc))
  
  bi_df <- bi_class(grid_df, x = norm_score, y = norm_disc, style = "equal", dim = 3)
  return(as.data.table(bi_df))
}

collect_model_data <- function(mname, task = "classif") {
  files <- list.files(file.path(base_dir, mname), pattern = paste0(task, ".*res"), full.names = TRUE)
  files <- files[sapply(files, is_valid_file)]
  if(mname == "glmnet" && task == "regr") files <- files[!grepl("233214", files)]
  
  res_list <- list()
  for (f in files) {
    tryCatch({
      d <- fread(f)
      if (mname == "glmnet") {
        def_row <- d[is_default == TRUE]
        if (nrow(def_row) == 0) def_row <- d[alpha == 1 & lambda == 0]
        sub_d <- d
        u_val <- norm01(sub_d$alpha)
        v_val <- norm01(log10(pmax(sub_d$lambda, 1e-4)))
      } else if (mname == "rpart") {
        def_row <- d[is_default == TRUE]
        if (nrow(def_row) == 0) def_row <- d[cp == 0.1 & maxdepth == 30 & minbucket == 7 & minsplit == 20]
        sub_d <- d[minsplit == def_row$minsplit[1] & minbucket == def_row$minbucket[1]]
        u_val <- norm01(sub_d$cp)
        v_val <- norm01(sub_d$maxdepth)
      } else if (mname == "svm") {
        def_row <- d[is_default == TRUE]
        if (nrow(def_row) == 0) def_row <- d[cost == 1]
        sub_d <- d
        u_val <- norm01(log10(pmax(sub_d$gamma, 1e-4)))
        v_val <- norm01(log10(pmax(sub_d$cost, 1e-4)))
      } else if (mname == "ranger") {
        if ("is_default" %in% names(d)) {
          def_row <- d[is_default == TRUE]
        } else {
          def_row <- d[num.trees == 500 & min.node.size == 1 & sample.fraction == 1]
          if (nrow(def_row) == 0) def_row <- d[num.trees == 500 & sample.fraction == 1]
        }
        sub_d <- d[mtry == def_row$mtry[1] & sample.fraction == def_row$sample.fraction[1]]
        u_val <- norm01(sub_d$num.trees)
        v_val <- norm01(log10(pmax(sub_d$min.node.size, 1)))
      } else if (mname == "xgboost") {
        def_row <- d[nrounds == 500 & eta == 0.3 & subsample == 1 & min_child_weight == 1 & lambda == 1 & alpha == 0]
        if (nrow(def_row) == 0 && "is_default" %in% names(d)) def_row <- d[is_default == TRUE]
        sub_d <- d[nrounds == 500 & min_child_weight == 1 & lambda == 1 & alpha == 0]
        u_val <- norm01(sub_d$eta)
        v_val <- norm01(sub_d$subsample)
        # store raw ranges so that axis tick labels match the normalized [0, 1] positions
        eta_rng_all <<- range(c(eta_rng_all, sub_d$eta), na.rm = TRUE)
        sub_rng_all <<- range(c(sub_rng_all, sub_d$subsample), na.rm = TRUE)
      }
      if (nrow(def_row) == 0 || nrow(sub_d) == 0) next
      
      n_rows <- nrow(sub_d)
      discs <- numeric(n_rows)
      
      if (task == "classif") {
        def_p <- strsplit(def_row$fold1_predictions[1], ";")[[1]]
        for (i in seq_len(n_rows)) {
          p_vec <- strsplit(sub_d$fold1_predictions[i], ";")[[1]]
          discs[i] <- mean(def_p != p_vec)
        }
        score_vals <- sub_d$perf_f1
      } else {
        def_p <- as.numeric(strsplit(def_row$fold1_predictions[1], ";")[[1]])
        y_true <- as.numeric(strsplit(def_row$fold1_truth[1], ";")[[1]])
        y_range <- max(y_true) - min(y_true)
        if (y_range == 0 || is.na(y_range)) next
        for (i in seq_len(n_rows)) {
          p_vec <- as.numeric(strsplit(sub_d$fold1_predictions[i], ";")[[1]])
          discs[i] <- mean(abs(def_p - p_vec) / y_range > 0.05)
        }
        score_vals <- 1 - (as.numeric(sub_d$perf_rmse) / y_range)
      }
      res_list[[length(res_list) + 1]] <- data.table(u = u_val, v = v_val, score = score_vals, disc = discs)
    }, error = function(e) cat("Error in file", basename(f), ":", e$message, "\n"))
  }
  all_d <- rbindlist(res_list)
  agg <- all_d[, .(score = mean(score, na.rm = TRUE), disc = mean(disc, na.rm = TRUE)), by = .(u = round(u, 3), v = round(v, 3))]
  return(agg)
}

make_gam_plot <- function(bi_dt, title, x_lab, y_lab, breaks_u, labels_x, breaks_v, labels_y) {
  ggplot(bi_dt, aes(x = u, y = v, fill = bi_class)) +
    geom_tile() +
    bi_scale_fill(pal = "GrPink2", dim = 3) +
    theme_minimal(base_size = 20) +
    labs(title = title, x = x_lab, y = y_lab) +
    theme(legend.position = "none",
          panel.grid = element_blank(),
          plot.title = element_text(size = 18, face = "plain", hjust = 0.5),
          axis.text = element_text(size = 14, color = "black"),
          axis.title = element_text(size = 16, family = "mono", color = "black")) +
    scale_x_continuous(breaks = breaks_u, labels = labels_x, expand = c(0, 0)) +
    scale_y_continuous(breaks = breaks_v, labels = labels_y, expand = c(0, 0))
}

generate_task_figure_gam <- function(task = "classif", x_label = "F1-score", task_title = "Classification", grid_res = 100) {
  cat("Generating 2D GAM surface for", task, "( grid_res =", grid_res, ")...\n")
  d_glmnet <- collect_model_data("glmnet", task)
  cat("  glmnet rows:", nrow(d_glmnet), "\n")
  d_rpart  <- collect_model_data("rpart",  task)
  cat("  rpart rows:", nrow(d_rpart), "\n")
  d_svm    <- collect_model_data("svm",    task)
  cat("  svm rows:", nrow(d_svm), "\n")
  d_ranger <- collect_model_data("ranger", task)
  cat("  ranger rows:", nrow(d_ranger), "\n")
  d_xgb    <- collect_model_data("xgboost",task)
  cat("  xgboost rows:", nrow(d_xgb), "\n")
  
  bi_glmnet <- fit_gam_surface(d_glmnet, grid_res = grid_res)
  bi_rpart  <- fit_gam_surface(d_rpart,  grid_res = grid_res)
  bi_svm    <- fit_gam_surface(d_svm,    grid_res = grid_res)
  bi_ranger <- fit_gam_surface(d_ranger, grid_res = grid_res)
  bi_xgb    <- fit_gam_surface(d_xgb,    grid_res = grid_res)
  
  brk_pts <- c(0, 0.25, 0.5, 0.75, 1.0)
  
  p_glmnet <- make_gam_plot(bi_glmnet, "Elastic Net", "alpha", "lambda",
                            breaks_u = brk_pts, labels_x = c("0", "0.25", "0.50", "0.75", "1"),
                            breaks_v = brk_pts, labels_y = c("0.001", "0.03", "1.0", "31.3", "1024"))

  p_rpart <- make_gam_plot(bi_rpart, "Decision Tree", "cp", "maxdepth",
                           breaks_u = brk_pts, labels_x = c("0", "0.25", "0.50", "0.75", "1"),
                           breaks_v = brk_pts, labels_y = c("1", "8", "15", "22", "30"))

  p_svm <- make_gam_plot(bi_svm, "SVM", "gamma", "cost",
                         breaks_u = brk_pts, labels_x = c("0.001", "0.03", "1", "32", "1024"),
                         breaks_v = brk_pts, labels_y = c("0.001", "0.03", "1", "32", "1024"))

  p_ranger <- make_gam_plot(bi_ranger, "Random Forests", "num.trees", "min.node.size",
                            breaks_u = brk_pts, labels_x = c("1", "500", "1000", "1500", "2000"),
                            breaks_v = brk_pts, labels_y = c("1", "50", "250", "1000", "5000"))

  p_xgb <- make_gam_plot(bi_xgb, "XGBoost", "eta", "subsample",
                         breaks_u = brk_pts, labels_x = format(signif(eta_rng_all[1] + brk_pts * diff(eta_rng_all), 2)),
                         breaks_v = brk_pts, labels_y = format(round(sub_rng_all[1] + brk_pts * diff(sub_rng_all), 2), nsmall = 2))

  legend_plot <- bi_legend(pal = "GrPink2",
                           dim = 3,
                           xlab = x_label,
                           ylab = "discrepancy",
                           size = 14) +
    theme(plot.background = element_rect(fill = "transparent", color = NA),
          panel.background = element_rect(fill = "transparent", color = NA))

  p_legend_box <- plot_grid(legend_plot, scale = 0.85)
  
  combined <- (p_glmnet + p_rpart) /
              (p_svm + p_ranger) /
              (p_xgb + p_legend_box)
  
  out_pdf <- file.path(fig_dir, paste0("fig3_joint_", task, ".pdf"))
  out_png <- file.path(fig_dir, paste0("fig3_joint_", task, ".png"))
  ggsave(out_pdf, combined, width = 11, height = 13)
  ggsave(out_png, combined, width = 11, height = 13, dpi = 600)
  cat("Generated GAM figure:", out_pdf, "\n")
}

generate_task_figure_gam("classif", "F1-score", "Tabular Classification", grid_res = 100)
generate_task_figure_gam("regr", "1 - NRMSE", "Tabular Regression", grid_res = 100)
