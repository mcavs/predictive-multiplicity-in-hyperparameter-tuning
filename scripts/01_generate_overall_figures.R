source("00_config.R")
library(data.table)
library(ggplot2)
library(scales)
library(RColorBrewer)
library(patchwork)

model_order <- c("kknn", "svm", "glmnet", "rpart", "ranger", "xgboost")
model_labels <- c(
  "kknn"    = "kNN",
  "svm"     = "SVM",
  "glmnet"  = "Elastic Net",
  "rpart"   = "Decision Tree",
  "ranger"  = "Random Forests",
  "xgboost" = "XGBoost"
)

# Set1 color palette from RColorBrewer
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
    strip.text = element_text(face = "plain", size = 20, color = "black"),
    strip.background = element_rect(fill = "gray95", color = "gray75"),
    plot.margin = margin(5, 10, 5, 5)
  )

# -----------------------------------------------------------------------------
# Data Ingestion & Preprocessing
# -----------------------------------------------------------------------------
dt_c <- fread(file = file.path(RESULTS_DIR, "summary_metrics/model_discrepancy.csv"))
dt_c_clean <- dt_c[!is.na(discrepancy) & discrepancy <= 1, .(
  task = "Classification",
  learner = factor(learner, levels = model_order),
  dataset_id = dataset_id,
  tunability = tunability,
  discrepancy = discrepancy
)]

tbl_means_c <- dt_c_clean[, .(
  mean_tun = mean(tunability, na.rm = TRUE),
  sd_tun   = sd(tunability, na.rm = TRUE),
  mean_disc = mean(discrepancy, na.rm = TRUE),
  sd_disc   = sd(discrepancy, na.rm = TRUE)
), by = learner]

dt_r_eps10 <- fread(file = file.path(INTER_DIR, "regr_model_discrepancy_eps10.csv"))
dt_r_clean <- dt_r_eps10[, .(
  task = "Regression",
  learner = factor(learner, levels = model_order),
  dataset_id = dataset_id,
  tunability = tunability_nrmse,
  discrepancy = discrepancy_eps10
)]

tbl_means_r <- dt_r_clean[, .(
  mean_tun = mean(tunability, na.rm = TRUE),
  sd_tun   = sd(tunability, na.rm = TRUE),
  mean_disc = mean(discrepancy, na.rm = TRUE),
  sd_disc   = sd(discrepancy, na.rm = TRUE)
), by = learner]

# Shared legend specification
legend_guide <- guides(color = guide_legend(
  nrow = 1, 
  override.aes = list(
    shape = 21,
    fill = set1_colors,
    color = "black",
    stroke = 1.3,
    size = 7.5,
    alpha = 1
  )
))

# -----------------------------------------------------------------------------
# Panel 1: Classification (tunability: ΔF1)
# -----------------------------------------------------------------------------
p_classif <- ggplot(dt_c_clean, aes(x = tunability, y = discrepancy, color = learner)) +
  geom_point(alpha = 0.35, size = 3.5) +
  geom_errorbar(data = tbl_means_c, aes(x = mean_tun, y = mean_disc, 
                                        ymin = pmax(0, mean_disc - sd_disc/2), 
                                        ymax = pmin(1, mean_disc + sd_disc/2)),
                width = 0.005, linewidth = 0.9, color = "gray25") +
  geom_errorbar(data = tbl_means_c, aes(x = mean_tun, y = mean_disc, 
                                        xmin = pmax(0, mean_tun - sd_tun/2), 
                                        xmax = pmin(1, mean_tun + sd_tun/2)),
                orientation = "y", width = 0.02, linewidth = 0.9, color = "gray25") +
  geom_point(data = tbl_means_c, aes(x = mean_tun, y = mean_disc, fill = learner), 
             color = "black", shape = 21, size = 7, stroke = 1.6) +
  facet_grid(. ~ task) +
  scale_color_manual(values = set1_colors, labels = model_labels) +
  scale_fill_manual(values = set1_colors, guide = "none") +
  scale_x_sqrt(breaks = c(0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49),
               labels = c("0%", "1%", "4%", "9%", "16%", "25%", "36%", "49%")) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1.02)) +
  labs(x = "tunability (ΔF1)", y = "discrepancy") +
  theme_paper +
  legend_guide

# -----------------------------------------------------------------------------
# Panel 2: Regression (tunability: ΔNRMSE)
# -----------------------------------------------------------------------------
p_regr <- ggplot(dt_r_clean, aes(x = tunability, y = discrepancy, color = learner)) +
  geom_point(alpha = 0.35, size = 3.5) +
  geom_errorbar(data = tbl_means_r, aes(x = mean_tun, y = mean_disc, 
                                        ymin = pmax(0, mean_disc - sd_disc/2), 
                                        ymax = pmin(1, mean_disc + sd_disc/2)),
                width = 0.005, linewidth = 0.9, color = "gray25") +
  geom_errorbar(data = tbl_means_r, aes(x = mean_tun, y = mean_disc, 
                                        xmin = pmax(0, mean_tun - sd_tun/2), 
                                        xmax = pmin(1, mean_tun + sd_tun/2)),
                orientation = "y", width = 0.02, linewidth = 0.9, color = "gray25") +
  geom_point(data = tbl_means_r, aes(x = mean_tun, y = mean_disc, fill = learner), 
             color = "black", shape = 21, size = 7, stroke = 1.6) +
  facet_grid(. ~ task) +
  scale_color_manual(values = set1_colors, labels = model_labels) +
  scale_fill_manual(values = set1_colors, guide = "none") +
  scale_x_sqrt(breaks = c(0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.36, 0.49),
               labels = c("0%", "1%", "4%", "9%", "16%", "25%", "36%", "49%")) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1.02)) +
  labs(x = "tunability (ΔNRMSE)", y = NULL) +
  theme_paper +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank()) +
  legend_guide

# Combine using patchwork with collected single legend at bottom
p_fig1 <- (p_classif + p_regr) + 
  plot_layout(guides = "collect") & 
  theme(legend.position = "bottom", legend.title = element_blank())

ggsave(file.path(FIG_DIR, "fig1_tradeoff_unified.pdf"), 
       p_fig1, width = 17, height = 8, device = cairo_pdf)
ggsave(file.path(FIG_DIR, "fig1_tradeoff_unified.png"), 
       p_fig1, width = 17, height = 8, dpi = 300)
cat("[OK] Figure 1 updated with distinct task-specific x-axis labels (ΔF1 and ΔNRMSE)!\n")
