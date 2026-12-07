# ==============================================================================
# SCRIPT: run_surrogate_models.R
# PROJECT: Predictive Multiplicity in Hyperparameter Tuning (ECML PKDD 2027)
# AUTHOR: Mustafa Cavus
# ==============================================================================
#
# METODOLOJİ VE VEKİL (SURROGATE) MODEL MİMARİSİ:
# ------------------------------------------------------------------------------
# 1. HEDEF:
#    Probst et al. (2019) çalışmasında her veri seti için ayrı ayrı kurulan statik
#    vekil modeller (surrogate regression) yerine, veri setinin yapısal meta-özelliklerini
#    de girdi olarak alan genel (meta-) vekil modeller oluşturulmaktadır:
#        hat{Tunability}  = f(theta_{norm}, log_{10}(n), log_{10}(p), log_{10}(n/p), prop_num, target_disp)
#        hat{Multiplicity} = g(theta_{norm}, log_{10}(n), log_{10}(p), log_{10}(n/p), prop_num, target_disp)
#
# 2. GİRDİ DEĞİŞKENLERİ:
#    - Model bazlı normalize edilmiş hiperparametreler (theta in [0, 1])
#    - log_n: log10(n) (Örneklem büyüklüğü)
#    - log_p: log10(p) (Öznitelik sayısı)
#    - log_n_p: log10(n / p) (Örneklem / boyut oranı - aşırı öğrenme baskısı)
#    - prop_num: Sayısal özniteliklerin oranı (Sürekli vs. kategorik yapı)
#    - target_disp: Hedef saçılımı (Sınıflandırma: azınlık sınıf oranı; Regresyon: CV = sd/mean)
#
# 3. VEKİL MODEL ALGORİTMASI VE DEĞERLENDİRME:
#    - Rastgele Orman (ranger, 150 ağaç, permütasyon değişken önemi)
#    - 5-Katlı Çapraz Doğrulama (5-Fold Cross Validation) ile R^2 ve RMSE kestirimi
# ==============================================================================
source("00_config.R")

suppressPackageStartupMessages({
  library(data.table)
  library(dplyr)
  library(ranger)
  library(ggplot2)
})

base_dir <- RESULTS_DIR
meta_file <- file.path(LATEX_DIR, "dataset_metafeatures.csv")
output_dir <- LATEX_DIR
figures_dir <- FIG_DIR

meta <- fread(file = meta_file)
meta[, dataset_id := as.character(dataset_id)]

# Full corpus (all configurations, no row sampling), built by 04a_build_surrogate_corpus.R
hp_sets <- list(glmnet = c("alpha", "lambda"), rpart = c("cp", "maxdepth", "minsplit", "minbucket"),
                svm = c("gamma", "cost"), ranger = c("num.trees", "min.node.size", "sample.fraction", "mtry"),
                xgboost = c("eta", "subsample", "max_depth", "nrounds"))
build_corpus <- function(mname, task_type) {
  dt <- readRDS(file.path(INTER_DIR, sprintf("surrogate_corpus_%s_%s.rds", mname, task_type)))
  hp <- hp_sets[[mname]]
  dt <- dt[, c(hp, "dataset_id", "log_n", "log_p", "log_n_p", "prop_num", "target_disp",
               "target_tunability", "target_discrepancy"), with = FALSE]
  setnames(dt, hp, paste0("hp_", gsub("[.]", "_", hp)))
  dt
}

# ------------------------------------------------------------------------------
# Değerlendirme Döngüsü (5 Algoritma x 2 Görev)
# ------------------------------------------------------------------------------
NTHREADS <- as.integer(Sys.getenv("PM_THREADS", "8"))
models <- c("glmnet", "rpart", "svm", "ranger", "xgboost")
tasks  <- c("classification", "regression")

results_summary <- list()
importance_list <- list()

for (tk in tasks) {
  for (md in models) {
    cat(sprintf("\n>>> Modelling Surrogate for %s - %s <<<\n", toupper(md), toupper(tk)))
    dt_corpus <- build_corpus(md, tk)
    cat(sprintf("  Corpus loaded: %d observations across %d datasets.\n", nrow(dt_corpus), length(unique(dt_corpus$dataset_id))))
    
    sub_dt <- dt_corpus   # all configurations, no sampling
    
    # Identify feature columns
    feat_cols <- setdiff(names(sub_dt), c("dataset_id", "target_tunability", "target_discrepancy", "fold"))
    hp_cols   <- feat_cols[startsWith(feat_cols, "hp_")]
    meta_cols <- setdiff(feat_cols, hp_cols)
    
    form_disc <- as.formula(paste("target_discrepancy ~", paste(feat_cols, collapse = " + ")))
    form_tun  <- as.formula(paste("target_tunability ~",  paste(feat_cols, collapse = " + ")))
    
    # 5-Fold Cross Validation
    set.seed(123)
    sub_dt[, fold := sample(rep(1:5, length.out = .N))]
    
    r2_disc <- numeric(5)
    r2_tun  <- numeric(5)
    rmse_disc <- numeric(5)
    rmse_tun  <- numeric(5)
    
    for (k in 1:5) {
      tr <- sub_dt[fold != k]
      te <- sub_dt[fold == k]
      
      rf_d <- ranger(form_disc, data = tr, num.trees = 100, num.threads = NTHREADS)
      rf_t <- ranger(form_tun,  data = tr, num.trees = 100, num.threads = NTHREADS)
      
      p_d <- predict(rf_d, data = te)$predictions
      p_t <- predict(rf_t, data = te)$predictions
      
      calc_r2 <- function(y, yh) 1 - sum((y - yh)^2) / sum((y - mean(y))^2)
      calc_rmse <- function(y, yh) sqrt(mean((y - yh)^2))
      
      r2_disc[k] <- calc_r2(te$target_discrepancy, p_d)
      r2_tun[k]  <- calc_r2(te$target_tunability, p_t)
      rmse_disc[k] <- calc_rmse(te$target_discrepancy, p_d)
      rmse_tun[k]  <- calc_rmse(te$target_tunability, p_t)
    }
    
    # Full fit for permutation importance
    full_rf_d <- ranger(form_disc, data = sub_dt, num.trees = 150, importance = "permutation", num.threads = NTHREADS)
    full_rf_t <- ranger(form_tun,  data = sub_dt, num.trees = 150, importance = "permutation", num.threads = NTHREADS)
    
    imp_d <- importance(full_rf_d)
    imp_t <- importance(full_rf_t)
    
    # Normalize importances to 100%
    imp_d_norm <- pmax(imp_d, 0) / sum(pmax(imp_d, 0)) * 100
    imp_t_norm <- pmax(imp_t, 0) / sum(pmax(imp_t, 0)) * 100
    
    # Categorize into HP vs Meta
    hp_imp_disc   <- sum(imp_d_norm[hp_cols])
    meta_imp_disc <- sum(imp_d_norm[meta_cols])
    hp_imp_tun    <- sum(imp_t_norm[hp_cols])
    meta_imp_tun  <- sum(imp_t_norm[meta_cols])
    
    results_summary[[length(results_summary) + 1]] <- data.table(
      Task = tk,
      Algorithm = md,
      R2_Discrepancy_Mean = mean(r2_disc),
      R2_Discrepancy_SD   = sd(r2_disc),
      RMSE_Discrepancy_Mean = mean(rmse_disc),
      R2_Tunability_Mean  = mean(r2_tun),
      R2_Tunability_SD    = sd(r2_tun),
      RMSE_Tunability_Mean  = mean(rmse_tun),
      HP_Share_Disc       = hp_imp_disc,
      Meta_Share_Disc     = meta_imp_disc,
      HP_Share_Tun        = hp_imp_tun,
      Meta_Share_Tun      = meta_imp_tun
    )
    
    importance_list[[length(importance_list) + 1]] <- data.table(
      Task = tk,
      Algorithm = md,
      Feature = feat_cols,
      Type = ifelse(startsWith(feat_cols, "hp_"), "Hyperparameter", "Meta-Feature"),
      Importance_Discrepancy = as.numeric(imp_d_norm),
      Importance_Tunability  = as.numeric(imp_t_norm)
    )
  }
}

dt_results <- rbindlist(results_summary)
dt_importance <- rbindlist(importance_list)

fwrite(dt_results, file.path(output_dir, "surrogate_models_performance.csv"))
fwrite(dt_importance, file.path(output_dir, "surrogate_feature_importance.csv"))
cat("\nResults saved to surrogate_models_performance.csv and surrogate_feature_importance.csv\n")

# ------------------------------------------------------------------------------
# Şekil 5: Meta-Öznitelik vs. Hiperparametre Göreceli Önemi (Figure 5)
# ------------------------------------------------------------------------------
plot_dt <- dt_results %>%
  select(Task, Algorithm, HP_Share_Disc, Meta_Share_Disc, HP_Share_Tun, Meta_Share_Tun) %>%
  tidyr::pivot_longer(cols = c(HP_Share_Disc, Meta_Share_Disc, HP_Share_Tun, Meta_Share_Tun),
                      names_to = "Metric", values_to = "Share") %>%
  mutate(
    Target = ifelse(grepl("Disc", Metric), "Discrepancy (Multiplicity)", "Tunability (Gain)"),
    Source = ifelse(grepl("HP", Metric), "Hyperparameters", "Dataset Meta-Features"),
    Algorithm = factor(toupper(Algorithm), levels = c("GLMNET", "RPART", "SVM", "RANGER", "XGBOOST")),
    Task = factor(ifelse(Task == "classification", "Classification (OpenML-CC18)", "Regression (OpenML-CTR23)"))
  )

p_importance <- ggplot(plot_dt, aes(x = Algorithm, y = Share, fill = Source)) +
  geom_bar(stat = "identity", position = "stack", width = 0.65, color = "black", size = 0.2) +
  facet_grid(Target ~ Task) +
  scale_fill_manual(values = c("Hyperparameters" = "#2b5c8f", "Dataset Meta-Features" = "#d95f02")) +
  theme_minimal() +
  labs(
    y = "Relative Permutation Importance (%)",
    x = "Machine Learning Algorithm",
    fill = "Source of Variance",
    title = "Decomposition of Variance: Hyperparameters vs. Dataset Meta-Features"
  ) +
  theme(
    legend.position = "bottom",
    strip.text = element_text(size = 11, face = "bold"),
    plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
    axis.text.x = element_text(angle = 25, hjust = 1, size = 9),
    axis.text.y = element_text(size = 9),
    panel.grid.minor = element_blank()
  )

fig5_pdf <- file.path(figures_dir, "fig5_surrogate_importance.pdf")
fig5_png <- file.path(figures_dir, "fig5_surrogate_importance.png")
ggsave(fig5_pdf, p_importance, width = 8.5, height = 6.0)
ggsave(fig5_png, p_importance, width = 8.5, height = 6.0, dpi = 300)
cat(sprintf("Figure 5 generated: %s\n", fig5_pdf))
