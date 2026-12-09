"""Usage: uv run python data/sample.py

Writes data/sample.parquet, the papers analysed: those of data/disruption.parquet that are
cited, have an abstract, and were examined by Epoch. Columns: arxiv_id, month, field, outcome,
title, abstract, n_refs, disruption, cites.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent
COLUMNS = ["arxiv_id", "month", "field", "outcome", "title", "abstract", "n_refs", "disruption", "cites"]


def main():
    papers = pd.read_parquet(DATA_DIR / "papers.parquet")
    scored = papers.merge(pd.read_parquet(DATA_DIR / "disruption.parquet"), on="arxiv_id")
    cited = scored[scored["cites"] >= 1]
    with_abstract = cited[cited["abstract"].notna()]
    sample = with_abstract[with_abstract["outcome"] != "not_examined"]
    sample = sample.assign(n_refs=sample["referenced_works"].map(len))[COLUMNS]
    sample.to_parquet(DATA_DIR / "sample.parquet", index=False)
    print(f"scored: {len(scored)}")
    print(f"cited: {len(cited)}")
    print(f"with abstract: {len(with_abstract)}")
    print(f"examined: {len(sample)}")


if __name__ == "__main__":
    main()
