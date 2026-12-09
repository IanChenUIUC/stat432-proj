# Run from proj/: Rscript analysis/q1_fit.R
# Writes analysis/q1.rds, read by q1_plot.R.
library(tidyverse)
library(arrow)
library(caret)

MONTHS <- sprintf("2026-%02d", 1:7)
K_GRID <- c(0, 5, 10, 20, 50, 100, 200)
MIN_CITES <- 2

#### ============ data =============

papers <- read_parquet("data/papers.parquet", col_select = c(month, outcome)) |>
  filter(month %in% MONTHS, outcome != "not_examined") |>
  mutate(ai = outcome == "disclosure", month = factor(month))

scored <- read_parquet("data/sample.parquet") |>
  filter(cites >= MIN_CITES) |>
  mutate(ai = outcome == "disclosure", month = factor(month), field = factor(field),
    log_refs = log1p(n_refs)) |>
  inner_join(read_parquet("data/embeddings.parquet"), by = "arxiv_id")

papers |>
  count(month)
scored |>
  count(ai)

#### ============ embedding PCA =============

pca <- prcomp(do.call(rbind, scored$embedding), scale = TRUE)
pcs <- as_tibble(pca$x[, 1:max(K_GRID)])
scored <- bind_cols(select(scored, -embedding), pcs)

#### ============ choosing k =============

controls <- function(k) c("month", "field", "log_refs", names(pcs)[seq_len(k)])

set.seed(432)
ctrl <- trainControl(method = "cv", index = createFolds(scored$disruption, k = 10,
  returnTrain = TRUE))

cv <- map(K_GRID, \(k) {
  fit <- train(reformulate(controls(k), "disruption"), data = scored, method = "lm",
    trControl = ctrl)
  tibble(k = k, rmse = fit$results$RMSE, rmse_sd = fit$results$RMSESD)
}) |>
  list_rbind()

K_BEST <- cv$k[which.min(cv$rmse)]

#### ============ AI effect =============

fit <- lm(reformulate(c("ai", controls(K_BEST)), "disruption"), data = scored)

ci <- confint(fit)["aiTRUE", ]
effects <- tibble(estimate = coef(fit)[["aiTRUE"]], se = coef(summary(fit))["aiTRUE",
  "Std. Error"], lower = ci[[1]], upper = ci[[2]], r2 = summary(fit)$r.squared,
  adj_r2 = summary(fit)$adj.r.squared)

saveRDS(list(papers = select(papers, month, ai), scored = select(scored, month, field, ai),
  cv = cv, k_best = K_BEST, effects = effects), "analysis/q1.rds")
