source("00_config.R")
library(ggplot2)
library(data.table)

# 1. Classification
dt_classif = fread(file = file.path(RESULTS_DIR, "summary_metrics/hp_discrepancy.csv"))
dt_classif[, task := "Classification"]
setnames(dt_classif, "discrepancy", "discrepancy_val")

# 2. Regression
dt_regr = fread(file = file.path(RESULTS_DIR, "summary_metrics/regr_hp_discrepancy.csv"))
dt_regr[, task := "Regression"]
setnames(dt_regr, "multiplicity", "discrepancy_val")

# Combine datasets
dt_combined = rbind(dt_classif[, .(task, learner, dataset_id, hyperparameter, discrepancy_val)],
                    dt_regr[, .(task, learner, dataset_id, hyperparameter, discrepancy_val)])

# Standardize model names to match verified paper convention
learner_names = c(
  "glmnet" = "Elastic Net",
  "rpart" = "Decision Tree",
  "kknn" = "kNN",
  "svm" = "SVM",
  "ranger" = "Random Forests",
  "xgboost" = "XGBoost"
)
dt_combined[, learner_clean := factor(learner_names[learner], 
                                     levels = c("kNN", "SVM", "Elastic Net", "Decision Tree", "Random Forests", "XGBoost"))]

# Filter out un-tuned or constant 0 hyperparameters
agg_mean = dt_combined[, .(mean_disc = mean(discrepancy_val, na.rm = TRUE)), by = .(learner_clean, hyperparameter)]
hps_active = agg_mean[mean_disc > 0.001, paste0(learner_clean, "___", hyperparameter)]
dt_combined = dt_combined[paste0(learner_clean, "___", hyperparameter) %in% hps_active]

# Order hyperparameters by overall mean discrepancy within each model
agg_order = dt_combined[, .(overall_mean = mean(discrepancy_val, na.rm = TRUE)), by = .(learner_clean, hyperparameter)]
dt_combined[, hp_key := paste0(learner_clean, "___", hyperparameter)]
hp_levels = agg_order[order(overall_mean), paste0(learner_clean, "___", hyperparameter)]
dt_combined[, hp_key := factor(hp_key, levels = hp_levels)]

dt_combined[, task := factor(task, levels = c("Classification", "Regression"))]

# GrPink2 color palette
# Classification = #b65252 (Pink / Rose)
# Regression     = #5b9cad (Teal / Green)
grpink_fill  <- c("Classification" = "#b65252", "Regression" = "#5b9cad")
grpink_color <- c("Classification" = "#732b2b", "Regression" = "#2c5b66")

p <- ggplot(dt_combined, aes(x = discrepancy_val, y = hp_key, fill = task, color = task)) +
  geom_boxplot(position = position_dodge(width = 0.75), 
               width = 0.65, 
               staplewidth = 0.5,
               outlier.size = 1.3, 
               outlier.alpha = 0.5,
               alpha = 0.65, 
               linewidth = 0.6) +
  facet_wrap(~ learner_clean, scales = "free", ncol = 2) +
  scale_y_discrete(labels = function(x) sub(".*___", "", x)) +
  scale_fill_manual(values = grpink_fill) +
  scale_color_manual(values = grpink_color) +
  theme_bw(base_size = 20) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 18),
    axis.title.x = element_text(size = 18, color = "black"),
    axis.title.y = element_blank(),
    axis.text.x = element_text(size = 15, color = "black"),
    axis.text.y = element_text(family = "Courier", size = 16, color = "black"),
    strip.background = element_rect(fill = "grey93", color = "grey70"),
    strip.text = element_text(face = "plain", size = 17, color = "black"),
    panel.grid.minor = element_blank(),
    plot.margin = margin(5, 10, 5, 5)
  ) +
  labs(
    x = "discrepancy",
    y = NULL
  )

ggsave(file.path(FIG_DIR, "fig2_hp_unified.pdf"), 
       p, width = 12, height = 9, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "fig2_hp_unified.png"), 
       p, width = 12, height = 9, dpi = 300)
cat("Figure 2 successfully regenerated as boxplot with Courier y-axis and base_size=20!\n")
