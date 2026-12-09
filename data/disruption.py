"""Usage: uv run python data/disruption.py

Writes data/disruption.parquet: arxiv_id, disruption (CD index), cites, for the papers of
data/papers.parquet submitted in MONTHS. A paper's citers are the papers of the WINDOW months
after its own; disruption is null when none cites it (an uncited paper's CD index is 0 by
construction).
"""

from pathlib import Path

import cdindex
import pandas as pd

DATA_DIR = Path(__file__).parent
MONTHS = [f"2026-{m:02d}" for m in range(1, 8)]
WINDOW = 3


def month_number(month: str) -> int:
    year, m = month.split("-")
    return 12 * int(year) + int(m)


def disruption(papers: pd.DataFrame, month: str) -> pd.DataFrame:
    """Disruption and citation count of the papers of month."""
    months_after = papers["month"].map(month_number) - month_number(month)
    window = papers[months_after.between(0, WINDOW)].assign(t=months_after)
    focal = window[window["t"] == 0]

    # Focal papers' references outside the window are placed before it.
    node_time = dict(zip(window["openalex_id"], window["t"]))
    for refs in focal["referenced_works"]:
        for ref in refs:
            node_time.setdefault(ref, -1)

    graph = cdindex.Graph()
    for work, t in node_time.items():
        graph.add_vertex(work, int(t))
    for work, refs in zip(window["openalex_id"], window["referenced_works"]):
        for ref in refs:
            if ref in node_time:
                graph.add_edge(work, ref)

    scores = pd.DataFrame(
        {
            "arxiv_id": focal["arxiv_id"],
            "disruption": [graph.cdindex(work, WINDOW) for work in focal["openalex_id"]],
            "cites": [sum(node_time[citer] > 0 for citer in graph.in_edges(work)) for work in focal["openalex_id"]],
        }
    )
    scores.loc[scores["cites"] == 0, "disruption"] = None
    return scores


def main():
    papers = pd.read_parquet(DATA_DIR / "papers.parquet")
    scores = pd.concat(disruption(papers, month) for month in MONTHS)
    scores.to_parquet(DATA_DIR / "disruption.parquet", index=False)
    print(scores.describe())


if __name__ == "__main__":
    main()
