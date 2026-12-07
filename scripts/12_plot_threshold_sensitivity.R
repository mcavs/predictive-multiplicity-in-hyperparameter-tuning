# Model-level tau sensitivity of regression discrepancy (Figure 5).
source("00_config.R")
library(data.table)
library(ggplot2)
library(scales)
library(RColorBrewer)

dt_sens <- fread(file = file.path(INTER_DIR, "regr_sensitivity.csv"))
dt_sens <- dt_sens[dataset_id != 233214]

dt_plot <- dt_sens[, .(
  mean_disc = mean(delta_discrepancy, na.rm = TRUE),
  se_disc   = sd(delta_discrepancy, na.rm = TRUE) / sqrt(.N)
), by = .(learner, threshold)]

model_order <- c("kknn", "svm", "glmnet", "rpart", "ranger", "xgboost")
model_labels <- c(
  "kknn"    = "kNN",
  "svm"     = "SVM",
  "glmnet"  = "Elastic Net",
  "rpart"   = "Decision Tree",
  "ranger"  = "Random Forests",
  "xgboost" = "XGBoost"
)
dt_plot[, learner := factor(learner, levels = model_order)]

set1_colors <- brewer.pal(n = 6, name = "Set1")
names(set1_colors) <- model_order

theme_paper <- theme_bw(base_size = 20) +
  theme(
    plot.title = element_blank(),
    plot.subtitle = element_blank(),
    axis.title = element_text(face = "plain", size = 20),
    axis.text = element_text(face = "plain", color = "black", size = 20),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "gray90", linewidth = 0.4),
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(face = "plain", size = 20),
    legend.box = "horizontal",
    legend.margin = margin(t = 5, b = 5),
    plot.margin = margin(10, 15, 10, 10)
  )

# Lines have show.legend = FALSE so lines never appear in legend.
# geom_point has aes(fill = learner), shape = 21, stroke = 1.3, color = "black".
# Legend is cleanly driven by fill!
p <- ggplot(dt_plot, aes(x = threshold, y = mean_disc, group = learner)) +
  geom_line(aes(color = learner), linewidth = 1.3, show.legend = FALSE) +
  geom_errorbar(aes(color = learner, ymin = pmax(0, mean_disc - se_disc), ymax = pmin(1, mean_disc + se_disc)),
                width = 0.006, linewidth = 0.8, show.legend = FALSE) +
  geom_point(aes(fill = learner), shape = 21, size = 6, stroke = 1.3, color = "black") +
  scale_color_manual(values = set1_colors, guide = "none") +
  scale_fill_manual(values = set1_colors, labels = model_labels) +
  scale_x_continuous(labels = percent_format(accuracy = 1), breaks = c(0.01, 0.02, 0.05, 0.10, 0.15, 0.20)) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1.02)) +
  labs(x = expression(paste("tolerance threshold (", tau, ")")), y = "discrepancy") +
  theme_paper +
  guides(fill = guide_legend(
    nrow = 1,
    override.aes = list(
      size = 7.5,
      stroke = 1.3,
      color = "black"
    )
  ))

ggsave(file.path(FIG_DIR, "fig_appendix_threshold_sensitivity.pdf"), 
       p, width = 12, height = 7.5, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "fig_appendix_threshold_sensitivity.png"), 
       p, width = 12, height = 7.5, dpi = 300)
cat("Figure 5 (threshold sensitivity) saved.\n")