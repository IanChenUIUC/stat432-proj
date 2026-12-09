# Impact and disruption of AI in math

Code for our STAT 432 (Fall 2026) project.
The report is [`reports/writeup.pdf`](reports/writeup.pdf).

Here, we study recent arXiv mathematics papers (January–July 2026) annotated by Epoch AI with whether the authors disclose AI use, together with the manuscripts OpenAI released in October 2026.
We measure each paper's influence by its citations within three months, and the nature of that influence by its disruption (CD) index.

We ask two narrow questions:

- **RQ1**: is disclosed AI use associated with more disruptive papers? We fit a linear model of disruption on AI disclosure, controlling for month, field, reference count and principal components of the SPECTER2 abstract embedding.
- **RQ2**: are OpenAI's manuscripts more likely to be among the top-cited papers? We train classifiers (penalized logistic regression, random forests) on arXiv papers to predict top-cited status, then apply them to OpenAI's manuscripts.

## Layout

```
.
├── analysis        # R: model fits (q*_fit.R) and figures (q*_plot.R)
│   └── fig
├── data            # Python: fetching, cleaning, disruption, embeddings
│   ├── ai-math-arxiv   # submodule: Epoch AI annotations
│   └── openai-math     # submodule: OpenAI manuscripts
└── reports         # proposal and writeup
```

## Reproducing

```sh
git submodule update --init
uv run python data/fetch.py 2026-{01..10}   # OpenAlex metadata, one file per month
uv run python data/clean.py
uv run python data/disruption.py
uv run python data/sample.py
uv run python data/embed.py
uv run python data/openai.py
Rscript analysis/q1_fit.R && Rscript analysis/q1_plot.R
Rscript analysis/q2_fit.R && Rscript analysis/q2_plot.R
quarto render reports/writeup.qmd
```

R dependencies: `tidyverse`, `arrow`, `caret`, `pROC`, `glmnet` and `ranger`.
