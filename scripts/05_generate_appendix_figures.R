source("00_config.R")
library(ggplot2)
library(data.table)
library(ggrepel)

dt = fread(file = file.path(INTER_DIR, "regr_hp_epsilon_sensitivity.csv"))

learner_names = c(
  "glmnet" = "Elastic Net",
  "rpart" = "Decision Tree",
  "kknn" = "kNN",
  "svm" = "SVM",
  "ranger" = "Random Forests",
  "xgboost" = "XGBoost"
)
dt[, learner_clean := factor(learner_names[learner], 
                             levels = c("kNN", "SVM", "Elastic Net", "Decision Tree", "Random Forests", "XGBoost"))]

# Include ALL parameters that are intended to be tuned for each learner!
# For elastic net: alpha and lambda
# For rpart: cp, maxdepth, minbucket
# For kknn: k
# For svm: cost, gamma
# For ranger: min.node.size, num.trees, mtry, sample.fraction
# For xgboost: subsample, eta, nrounds, alpha, min_child_weight, lambda
active_params_list = list(
  "Elastic Net" = c("lambda", "alpha"),
  "Decision Tree" = c("cp", "maxdepth", "minbucket"),
  "kNN" = c("k"),
  "SVM" = c("cost", "gamma"),
  "Random Forests" = c("min.node.size", "num.trees", "mtry", "sample.fraction"),
  "XGBoost" = c("subsample", "eta", "nrounds", "alpha", "min_child_weight", "lambda")
)

active_keys = unlist(lapply(names(active_params_list), function(l) paste0(l, "___", active_params_list[[l]])))
dt_filtered = dt[paste0(learner_clean, "___", hyperparameter) %in% active_keys]

# Compute mean and standard error
agg = dt_filtered[, .(
  mean_disc = mean(discrepancy, na.rm = TRUE),
  se_disc   = sd(discrepancy, na.rm = TRUE) / sqrt(.N),
  n         = .N
), by = .(learner_clean, hyperparameter, epsilon)]

# End points at epsilon = 0.20 for labeling
end_points = agg[abs(epsilon - 0.20) < 1e-4]

param_palette <- c(
  "eta" = "#E41A1C",
  "subsample" = "#377EB8",
  "nrounds" = "#4DAF4A",
  "alpha" = "#984EA3",
  "min_child_weight" = "#FF7F00",
  "lambda" = "#A65628",
  "cp" = "#E41A1C",
  "maxdepth" = "#377EB8",
  "minbucket" = "#4DAF4A",
  "min.node.size" = "#E41A1C",
  "num.trees" = "#377EB8",
  "mtry" = "#4DAF4A",
  "sample.fraction" = "#984EA3",
  "cost" = "#E41A1C",
  "gamma" = "#377EB8",
  "k" = "#377EB8"
)

# Invisible dummy data to expand bottom row y-limits
dummy_data <- data.table(
  learner_clean = factor(c("random forest", "random forest", "xgboost", "xgboost"),
                         levels = c("k-nn", "svm", "elastic net", "decision tree", "random forest", "xgboost")),
  epsilon = c(0.01, 0.20, 0.01, 0.20),
  mean_disc = c(-0.06, 0.85, -0.06, 1.05),
  hyperparameter = factor(c("min.node.size", "min.node.size", "eta", "eta"))
)

p <- ggplot(agg, aes(x = epsilon, y = mean_disc, color = hyperparameter, group = hyperparameter)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2.2) +
  geom_errorbar(aes(ymin = pmax(0, mean_disc - se_disc), ymax = mean_disc + se_disc), 
                width = 0.005, linewidth = 0.4, alpha = 0.6) +
  geom_text_repel(
    data = end_points,
    aes(x = epsilon, y = mean_disc, label = hyperparameter),
    xlim = c(0.21, 0.29),
    direction = "y",
    hjust = 0,
    size = 3.6,
    family = "mono",
    segment.color = "grey60",
    segment.size = 0.4,
    box.padding = 0.15,
    point.padding = 0.1,
    max.overlaps = Inf,
    show.legend = FALSE
  ) +
  facet_wrap(~ learner_clean, scales = "free_y", ncol = 2) +
  scale_x_continuous(
    breaks = c(0.01, 0.05, 0.10, 0.15, 0.20),
    labels = c("0.01", "0.05", "0.10", "0.15", "0.20"),
    limits = c(0.008, 0.295),
    expand = c(0, 0)
  ) +
  scale_color_manual(values = param_palette) +
  theme_bw(base_size = 14) +
  theme(
    legend.position = "none",
    strip.background = element_rect(fill = "grey94", color = "grey80"),
    strip.text = element_text(face = "plain", size = 13),
    axis.title = element_text(face = "plain", size = 14),
    axis.text = element_text(face = "plain", size = 11),
    panel.grid.minor = element_blank()
  ) +
  labs(
    x = "tolerance threshold",
    y = "discrepancy"
  )

ggsave(file.path(FIG_DIR, "fig_appendix_hp_sensitivity.pdf"), p, width = 10, height = 8.5)
ggsave(file.path(FIG_DIR, "fig_appendix_hp_sensitivity.png"), p, width = 10, height = 8.5, dpi = 200)
cat("Figure B2 generated successfully with alpha included and white margin!\n")
