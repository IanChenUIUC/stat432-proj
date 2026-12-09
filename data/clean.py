"""Usage: uv run python data/clean.py

Writes data/papers.parquet: the papers of data/openalex/ that can be placed in the citation
graph, with the same columns. Drops papers OpenAlex has no record of, papers sharing an
OpenAlex work with another paper (the work's references cannot be attributed to either), and
papers with an empty reference list (OpenAlex failed to parse their references).
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent


def main():
    fetched = pd.concat(pd.read_parquet(path) for path in sorted((DATA_DIR / "openalex").glob("*.parquet")))
    matched = fetched.dropna(subset=["openalex_id"])
    unique = matched[~matched["openalex_id"].duplicated(keep=False)]
    papers = unique[unique["referenced_works"].map(len) > 0]
    papers.to_parquet(DATA_DIR / "papers.parquet", index=False)
    print(f"fetched: {len(fetched)}")
    print(f"dropped unmatched: {len(fetched) - len(matched)}")
    print(f"dropped sharing an OpenAlex work: {len(matched) - len(unique)}")
    print(f"dropped empty reference list: {len(unique) - len(papers)}")
    print(f"papers: {len(papers)}")


if __name__ == "__main__":
    main()
