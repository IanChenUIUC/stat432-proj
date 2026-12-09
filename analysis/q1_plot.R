# Run from proj/ after q1_fit.R: Rscript analysis/q1_plot.R
library(tidyverse)

FIG <- "analysis/fig"
MIN_FIELD_PAPERS <- 20

THEME <- theme(axis.title = element_text(size = 10), axis.text = element_text(size = 9),
  strip.text = element_text(size = 9), legend.text = element_text(size = 9),
  legend.title = element_blank(), legend.position = "bottom", legend.box.spacing = unit(3,
    "pt"), legend.margin = margin(0, 0, 0, 0), plot.margin = margin(b = 2,
    t = 5, r = 5, l = 5))

q1 <- readRDS("analysis/q1.rds")

#### ============ exploratory =============

bind_rows(q1$papers |>
  mutate(set = "All papers"), q1$scored |>
  mutate(set = "Papers with 2+ citations")) |>
  group_by(set, month) |>
  summarise(share = mean(ai), .groups = "drop") |>
  ggplot(aes(x = month, y = share, shape = set, group = set)) + geom_line(linewidth = 0.4) +
  geom_point(size = 1.8) + theme_bw() + scale_x_discrete(name = "Submission month") +
  scale_y_continuous(name = "Share disclosing AI use") + THEME
ggsave(file.path(FIG, "q1_ai_by_month.pdf"), width = 122, height = 60, units = "mm")

q1$scored |>
  group_by(field) |>
  summarise(n = n(), share = mean(ai)) |>
  filter(n >= MIN_FIELD_PAPERS) |>
  ggplot(aes(x = share, y = reorder(str_remove(field, "^math\\."),
    share))) + geom_col(fill = "grey50", width = 0.7) + theme_bw() +
  scale_x_continuous(name = "Share disclosing AI use") + scale_y_discrete(name = "Field") +
  THEME
ggsave(file.path(FIG, "q1_ai_by_field.pdf"), width = 122, height = 80, units = "mm")

#### ============ choosing k =============

q1$cv |>
  ggplot(aes(x = k, y = rmse)) + geom_line(linewidth = 0.4) + geom_point(size = 1.8) +
  geom_vline(xintercept = q1$k_best, linetype = "dashed", colour = "orange") +
  theme_bw() + scale_x_continuous(name = "Principal components (k)", breaks = q1$cv$k) +
  scale_y_continuous(name = "10-fold CV RMSE") + THEME
ggsave(file.path(FIG, "q1_cv_k.pdf"), width = 122, height = 50, units = "mm")

#### ============ AI effect =============

print(q1$effects, width = 120)
