# ==============================================================================
# Script: 04b_plot_surrogate_importance_appendix.R
# Purpose: Generate Appendix Figure for Variance Decomposition of Permutation
#          Feature Importance in Meta-Surrogate Models (Figure B.3 / Fig 5).
# Requirements: ggplot2, data.table
# Output: latex/figures/fig5_surrogate_importance.pdf (.png)
# ==============================================================================
source("00_config.R")

library(data.table)
library(ggplot2)

csv_path <- file.path("..", "latex", "surrogate_feature_importance.csv")
if (!file.exists(csv_path)) {
  csv_path <- file.path(LATEX_DIR, "surrogate_feature_importance.csv")
}

dt <- fread(file = csv_path)

# Aggregate into Hyperparameters vs Dataset Meta-Features
agg_dt <- dt[, .(
  Multiplicity = sum(Importance_Discrepancy),
  Tunability = sum(Importance_Tunability)
), by = .(Task, Algorithm, Type)]

# Normalize each group so they sum exactly to 100%
agg_dt[, Multiplicity := Multiplicity / sum(Multiplicity) * 100, by = .(Task, Algorithm)]
agg_dt[, Tunability := Tunability / sum(Tunability) * 100, by = .(Task, Algorithm)]

# Melt into long format for facetting
m_dt <- melt(agg_dt, id.vars = c("Task", "Algorithm", "Type"),
             measure.vars = c("Multiplicity", "Tunability"),
             variable.name = "Target", value.name = "Share")

# Format factor levels and clean display names
m_dt[, Algorithm := factor(Algorithm, 
                           levels = c("glmnet", "rpart", "svm", "ranger", "xgboost"),
                           labels = c("Elastic Net", "Decision Tree", "SVM", "Random Forests", "XGBoost"))]

m_dt[, Task := factor(Task,
                      levels = c("classification", "regression"),
                      labels = c("Classification", "Regression"))]

m_dt[, Type := factor(Type,
                      levels = c("Meta-Feature", "Hyperparameter"),
                      labels = c("Dataset Meta-Features", "Hyperparameters"))]

m_dt[, Target := factor(Target,
                        levels = c("Multiplicity", "Tunability"),
                        labels = c("discrepancy", "tunability"))]

# Custom academic color palette matching GrPink2 palette
colors <- c("Hyperparameters" = "#5b9cad", "Dataset Meta-Features" = "#b65252")

# Build ggplot without chart title, without OpenML strings, and without x-axis label
p <- ggplot(m_dt, aes(x = Algorithm, y = Share, fill = Type)) +
  geom_bar(stat = "identity", position = "stack", width = 0.68, color = "black", linewidth = 0.3) +
  facet_grid(Task ~ Target) +
  scale_fill_manual(values = colors, name = "Feature Type:") +
  scale_y_continuous(labels = function(x) paste0(x, "%"), expand = c(0, 0), limits = c(0, 100.5)) +
  theme_bw(base_size = 11) +
  theme(
    axis.title.x = element_blank(),
    axis.title.y = element_text(size = 11, face = "plain", margin = margin(r = 8)),
    axis.text.x = element_text(size = 9.5, angle = 25, hjust = 1, face = "plain", color = "black"),
    axis.text.y = element_text(size = 9, face = "plain", color = "black"),
    strip.text = element_text(size = 10.5, face = "plain"),
    strip.background = element_rect(fill = "#EDEDED", color = "gray60"),
    legend.position = "bottom",
    legend.title = element_text(size = 10, face = "plain"),
    legend.text = element_text(size = 9.5, face = "plain"),
    legend.box.margin = margin(t = 2),
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "gray50", fill = NA, linewidth = 0.6)
  ) +
  ylab("Variance Explained (%)")

out_pdf <- file.path("..", "latex", "figures", "fig5_surrogate_importance.pdf")
out_png <- file.path("..", "latex", "figures", "fig5_surrogate_importance.png")

if (!dir.exists(dirname(out_pdf))) {
  out_pdf <- file.path(FIG_DIR, "fig5_surrogate_importance.pdf")
  out_png <- file.path(FIG_DIR, "fig5_surrogate_importance.png")
}

ggsave(out_pdf, plot = p, width = 8.5, height = 5.2, units = "in")
ggsave(out_png, plot = p, width = 8.5, height = 5.2, units = "in", dpi = 300)
message("Figure successfully saved to: ", out_pdf)
