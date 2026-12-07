source("00_config.R")
library(mlr3)
library(data.table)

extract_meta <- function(task_type = "classification") {
  dir_path <- file.path(DATASETS_DIR, task_type)
  files <- list.files(dir_path, pattern = "\\.rds$", full.names = TRUE)
  
  meta_list <- list()
  for (f in files) {
    tryCatch({
      obj <- readRDS(f)
      tsk <- obj$task
      t_id <- as.character(obj$task_id)
      t_name <- obj$task_name
      
      n <- tsk$nrow
      p <- length(tsk$feature_names)
      ft <- tsk$feature_types
      n_num <- sum(ft$type %in% c("numeric", "integer"))
      n_cat <- sum(ft$type %in% c("factor", "ordered", "character", "logical"))
      prop_num <- n_num / p
      
      y <- tsk$truth()
      if (task_type == "classification") {
        tbl <- table(y)
        imbalance_ratio <- min(tbl) / sum(tbl) # minority class ratio
        target_dispersion <- imbalance_ratio
      } else {
        # coefficient of variation or normalized IQR
        y_sd <- sd(y, na.rm = TRUE)
        y_mean <- mean(y, na.rm = TRUE)
        cv_val <- if (abs(y_mean) > 1e-5) y_sd / abs(y_mean) else y_sd
        target_dispersion <- cv_val
      }
      
      meta_list[[length(meta_list) + 1]] <- data.table(
        task_type = task_type,
        dataset_id = t_id,
        dataset_name = t_name,
        n = n,
        p = p,
        log_n = log10(n),
        log_p = log10(p),
        log_n_p = log10(n / p),
        prop_num = prop_num,
        prop_cat = 1 - prop_num,
        target_disp = target_dispersion
      )
    }, error = function(e) cat("Error in file", basename(f), ":", e$message, "\n"))
  }
  rbindlist(meta_list)
}

meta_classif <- extract_meta("classification")
meta_regr <- extract_meta("regression")
all_meta <- rbind(meta_classif, meta_regr)
cat("Extracted metafeatures for", nrow(all_meta), "datasets:\n")
print(head(all_meta, 5))
fwrite(all_meta, file.path(LATEX_DIR, "dataset_metafeatures.csv"))
cat("Saved to dataset_metafeatures.csv\n")
