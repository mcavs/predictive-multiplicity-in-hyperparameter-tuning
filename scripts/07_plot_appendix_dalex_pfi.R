source("00_config.R")
library(data.table)
library(ggplot2)

dt <- fread(file = file.path(LATEX_DIR, "dalex_pfi_results.csv"))

var_labels <- c(
  "log_n" = "log10(n)",
  "log_p" = "log10(p)",
  "log_n_p" = "log10(n/p)",
  "prop_num" = "numeric feature ratio",
  "target_disp" = "target dispersion",
  "alpha" = "alpha",
  "lambda" = "lambda",
  "cp" = "cp",
  "maxdepth" = "maxdepth",
  "minsplit" = "minsplit",
  "minbucket" = "minbucket",
  "k" = "k",
  "gamma" = "gamma",
  "cost" = "cost",
  "num.trees" = "num.trees",
  "min.node.size" = "min.node.size",
  "sample.fraction" = "sample.fraction",
  "mtry" = "mtry",
  "eta" = "eta",
  "subsample" = "subsample",
  "max_depth" = "max_depth",
  "nrounds" = "nrounds",
  "min_child_weight" = "min_child_weight"
)

dt[, var_clean := ifelse(variable %in% names(var_labels), var_labels[variable], variable)]

model_levels <- c("Elastic Net", "Decision Tree", "kNN", "SVM", "Random Forests", "XGBoost")
dt[, model := factor(model, levels = model_levels)]
dt[, task := factor(task, levels = c("Classification", "Regression"))]

# Model-specific unique key for y-axis so levels do not repeat or conflict
dt[, model_var := paste(model, var_clean, sep = "___")]
model_order <- dt[, .(mean_imp = mean(importance)), by = model_var]
dt[, model_var := factor(model_var, levels = model_order[order(mean_imp), model_var])]

# Colors matching GrPink2 palette:
# Classification = #b65252 (pink/rose), Regression = #5b9cad (green/teal)
task_colors <- c("Classification" = "#b65252", "Regression" = "#5b9cad")

p <- ggplot(dt, aes(x = importance, y = model_var, color = task, group = task)) +
  geom_segment(aes(x = 0, xend = importance, y = model_var, yend = model_var),
               position = position_dodge(width = 0.55), linewidth = 0.5, alpha = 0.45) +
  geom_point(position = position_dodge(width = 0.55), size = 2.4) +
  facet_wrap(~ model, scales = "free_y", ncol = 2) +
  scale_y_discrete(labels = function(x) sub(".*___", "", x)) +
  scale_color_manual(values = task_colors, name = NULL) +
  guides(color = guide_legend(override.aes = list(size = 4.5))) +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 13, face = "plain"),
    strip.background = element_rect(fill = "grey94", color = "grey80"),
    strip.text = element_text(face = "plain", size = 11),
    axis.title.x = element_text(face = "plain", size = 12),
    axis.title.y = element_blank(),
    axis.text.x = element_text(face = "plain", size = 9, color = "black"),
    axis.text.y = element_text(face = "plain", size = 9, color = "black", family = "mono"),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(color = "grey95", linewidth = 0.3)
  ) +
  labs(
    x = "permutational feature importance score"
  )

out_pdf <- file.path(FIG_DIR, "fig_appendix_dalex_pfi.pdf")
out_png <- file.path(FIG_DIR, "fig_appendix_dalex_pfi.png")

ggsave(out_pdf, p, width = 10, height = 8.5, device = cairo_pdf)
ggsave(out_png, p, width = 10, height = 8.5, dpi = 300)
cat("[OK] Saved redesigned single y-axis DALEX PFI plot successfully!\n")
