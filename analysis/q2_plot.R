# Run from proj/ after q2_fit.R: Rscript analysis/q2_plot.R
library(tidyverse)

FIG <- "analysis/fig"
MIN_BIN_PAPERS <- 10

THEME <- theme(axis.title = element_text(size = 10), axis.text = element_text(size = 9),
  strip.text = element_text(size = 9), legend.text = element_text(size = 9),
  legend.title = element_blank(), legend.position = "bottom", legend.box.spacing = unit(3,
    "pt"), legend.margin = margin(0, 0, 0, 0), plot.margin = margin(b = 2,
    t = 5, r = 5, l = 5))

q2 <- readRDS("analysis/q2.rds")

#### ============ evaluation =============

print(q2$metrics, width = 120)
q2$glmnet_tune

q2$oof |>
  pivot_longer(c(p, p_platt), names_to = "calibration", values_to = "prob") |>
  mutate(calibration = if_else(calibration == "p", "Raw", "Platt-scaled"), bin = cut(prob,
    breaks = c(0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1), include.lowest = TRUE)) |>
  group_by(model, calibration, bin) |>
  summarise(mean_p = mean(prob), observed = mean(y), n = n(), .groups = "drop") |>
  filter(n >= MIN_BIN_PAPERS) |>
  ggplot(aes(x = mean_p, y = observed, shape = calibration, group = calibration)) +
  geom_abline(colour = "grey50") + geom_line(linewidth = 0.4) + geom_point(size = 1.8) +
  facet_wrap(vars(model)) + coord_equal(xlim = c(0, 0.4), ylim = c(0, 0.4)) +
  theme_bw() + scale_x_continuous(name = "Mean predicted probability in bin") +
  scale_y_continuous(name = "Observed share of top papers") + THEME
ggsave(file.path(FIG, "q2_reliability.pdf"), width = 122, height = 60, units = "mm")

#### ============ OpenAI manuscripts =============

q2$best

bind_rows(q2$oof |>
  filter(model == q2$best) |>
  transmute(set = "arXiv (out-of-fold)",
    p = p_platt), q2$openai |>
  transmute(set = "OpenAI manuscripts", p = p_platt)) |>
  ggplot(aes(x = p)) + geom_histogram(aes(y = after_stat(density *
  width)), bins = 40, fill = "grey50") +
  facet_wrap(vars(set), ncol = 1) + theme_bw() +
  scale_x_continuous(name = "Predicted probability of top 5% (Platt-scaled)") +
  scale_y_continuous(name = "Share of papers") +
  THEME
ggsave(file.path(FIG, "q2_openai.pdf"), width = 122, height = 60, units = "mm")

q2$openai |>
  arrange(desc(p_platt)) |>
  select(title, discipline, refs, p_platt) |>
  head(20) |>
  print(width = 120)
