# Run from proj/: Rscript analysis/q2_fit.R
# Writes analysis/q2.rds, read by q2_plot.R.
library(tidyverse)
library(arrow)
library(caret)
library(pROC)

TOP_QUANTILE <- 0.95
N_PCS <- 50

features <- function(df) {
  emb <- do.call(rbind, df$embedding)
  colnames(emb) <- str_c("E", seq_len(ncol(emb)))
  cbind(log_refs = df$log_refs, emb)
}

auroc <- function(probs, y) as.numeric(auc(roc(y, probs, levels = c(0, 1), direction = "<",
  quiet = TRUE)))
avg_precision <- function(probs, y) {
  o <- order(probs, decreasing = TRUE)
  precision <- cumsum(y[o])/seq_along(o)
  mean(precision[y[o] == 1])
}
brier <- function(probs, y) mean((y - probs)^2)
clip <- function(p, eps = 0.001) pmin(pmax(p, eps), 1 - eps)

#### ============ data =============

arxiv <- read_parquet("data/sample.parquet") |>
  group_by(month) |>
  mutate(top = cites >= quantile(cites, TOP_QUANTILE)) |>
  ungroup() |>
  mutate(log_refs = log1p(n_refs)) |>
  inner_join(read_parquet("data/embeddings.parquet"), by = "arxiv_id")

openai <- read_parquet("data/openai.parquet") |>
  mutate(log_refs = log1p(refs))

arxiv |>
  count(top)
nrow(openai)

X <- features(arxiv)
y <- factor(if_else(arxiv$top, "Yes", "No"), levels = c("No", "Yes"))

pca <- prcomp(X[, -1], scale = TRUE)
pcs <- function(X) cbind(log_refs = X[, "log_refs"], predict(pca, X[, -1])[, 1:N_PCS])
inputs <- list(`Penalized logistic` = identity, `Random forest` = identity,
  `Random forest (PCs)` = pcs)

#### ============ models =============

set.seed(432)
ctrl <- trainControl(method = "cv", index = createFolds(y, k = 10, returnTrain = TRUE),
  classProbs = TRUE, summaryFunction = twoClassSummary, savePredictions = "final")

forest <- function(X) {
  train(x = X, y = y, method = "ranger", trControl = ctrl, metric = "ROC",
    tuneGrid = data.frame(mtry = floor(sqrt(ncol(X))), splitrule = "gini",
      min.node.size = 1), num.threads = 0)
}

fits <- list(`Penalized logistic` = train(x = X, y = y, method = "glmnet", trControl = ctrl,
  metric = "ROC"), `Random forest` = forest(X), `Random forest (PCs)` = forest(pcs(X)))

#### ============ evaluation =============

oof <- imap(fits, \(fit, name) {
  fit$pred |>
    arrange(rowIndex) |>
    transmute(model = name, p = Yes, y = as.numeric(obs == "Yes"))
}) |>
  list_rbind()

platt <- map(split(oof, oof$model), \(d) glm(y ~ qlogis(clip(p)), family = binomial,
  data = d))

oof <- oof |>
  group_by(model) |>
  mutate(p_platt = predict(platt[[first(model)]], pick(p), type = "response")) |>
  ungroup()

metrics <- oof |>
  group_by(model) |>
  summarise(AUROC = auroc(p, y), AP = avg_precision(p, y), Brier = brier(p, y),
    Brier_platt = brier(p_platt, y), mean_p = mean(p), prevalence = mean(y))

#### ============ OpenAI manuscripts =============

BEST <- metrics$model[which.max(metrics$AUROC)]

openai <- openai |>
  mutate(p = predict(fits[[BEST]], inputs[[BEST]](features(openai)), type = "prob")$Yes,
    p_platt = predict(platt[[BEST]], tibble(p = p), type = "response")) |>
  select(folder, title, discipline, refs, p, p_platt)

saveRDS(list(oof = oof, metrics = metrics, best = BEST,
  glmnet_tune = fits[["Penalized logistic"]]$bestTune,
  openai = openai), "analysis/q2.rds")
