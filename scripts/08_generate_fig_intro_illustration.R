# Conceptual illustration for the Introduction (Figure 1):
# a default and a tuned classifier evaluated on the same 20 test observations.
# Accuracy rises from 70% to 80% (+10 pp), yet 30% of predictions change:
#   W->R (4 obs.): corrections required by the gain
#   R->W (2 obs.): previously correct predictions that are broken
# Identity: delta = dAcc + 2 * p_RW  ->  0.30 = 0.10 + 2 * 0.10
source("00_config.R")

library(ggplot2)
library(ggalluvial)
library(RColorBrewer)

set1 <- brewer.pal(9, "Set1")

flows <- data.frame(
  default = c("correct", "correct", "incorrect", "incorrect"),
  tuned   = c("correct", "incorrect", "correct", "incorrect"),
  n       = c(12, 2, 4, 2),
  type    = c("unchanged", "broken (correct to incorrect)",
              "corrected (incorrect to correct)", "unchanged")
)
flows$default <- factor(flows$default, levels = c("correct", "incorrect"))
flows$tuned   <- factor(flows$tuned,   levels = c("correct", "incorrect"))
flows$type    <- factor(flows$type, levels = c("corrected (incorrect to correct)",
                                               "broken (correct to incorrect)",
                                               "unchanged"))

flow_cols <- setNames(c(set1[3], set1[1], "gray80"), levels(flows$type))

p <- ggplot(flows, aes(axis1 = default, axis2 = tuned, y = n)) +
  geom_alluvium(aes(fill = type), width = 0.22, alpha = 0.85, knot.pos = 0.4) +
  geom_stratum(width = 0.22, fill = "white", color = "black") +
  geom_text(stat = "stratum", aes(label = paste0(after_stat(stratum), "\n(", after_stat(count), ")")),
            size = 6.5) +
  scale_x_discrete(limits = c("default model\naccuracy = 70%", "tuned model\naccuracy = 80%"),
                   expand = c(0.12, 0.12)) +
  scale_fill_manual(values = flow_cols) +
  labs(y = "number of test observations", x = NULL, fill = NULL) +
  theme_bw(base_size = 20) +
  theme(
    axis.text.x = element_text(color = "black", size = 19),
    axis.text.y = element_text(color = "black"),
    panel.grid = element_blank(),
    panel.border = element_blank(),
    axis.ticks.x = element_blank(),
    legend.position = "bottom", legend.direction = "vertical",
    legend.text = element_text(size = 18),
    plot.caption = element_text(hjust = 0.5, size = 17, margin = margin(t = 10))
  )

out <- file.path(FIG_DIR, "fig0_intro_illustration")
ggsave(paste0(out, ".pdf"), p, width = 10, height = 7.5, device = cairo_pdf)
ggsave(paste0(out, ".png"), p, width = 10, height = 7.5, dpi = 200)
cat("Introduction illustration saved.\n")
