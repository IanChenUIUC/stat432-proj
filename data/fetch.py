"""Usage: uv run python data/fetch.py MONTH...

Writes data/openalex/<MONTH>.parquet, one row per Epoch paper of MONTH (YYYY-MM):
Epoch's arxiv_id, month, field, outcome, and OpenAlex's openalex_id, title, abstract,
referenced_works (null when OpenAlex has no record). Months already written are skipped.
"""

import re
import sys
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent
EPOCH_PAPERS = DATA_DIR / "ai-math-arxiv" / "data" / "math_papers.csv.gz"
OPENALEX_DIR = DATA_DIR / "openalex"
IDS_PER_REQUEST = 50
MAX_RETRIES = 3
ARXIV_DOI_PREFIX = "https://doi.org/10.48550/arxiv."
ARXIV_ABS_URL = re.compile(r"^https?://arxiv\.org/abs/(.+?)(v\d+)?$")


def abstract_text(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Text of an abstract stored as {word: [positions]}."""
    if not inverted_index:
        return None
    words = {}
    for word, positions in inverted_index.items():
        for i in positions:
            words[i] = word
    return " ".join(words[i] for i in sorted(words))


def arxiv_ids_of(work: dict) -> set[str]:
    """arXiv ids listed on a work. A work merged with its journal version has the
    journal DOI as its doi, so the ids are also read from its arXiv locations."""
    ids = set()
    for location in work["locations"]:
        match = ARXIV_ABS_URL.match(location["landing_page_url"] or "")
        if match:
            ids.add(match.group(1))
    doi = work["doi"] or ""
    if doi.startswith(ARXIV_DOI_PREFIX):
        ids.add(doi.removeprefix(ARXIV_DOI_PREFIX))
    return ids


def get_works(arxiv_ids: list[str]) -> list[dict]:
    """OpenAlex works for the arXiv DOIs of arxiv_ids."""
    params = {
        "filter": "doi:" + "|".join(f"10.48550/arxiv.{a}" for a in arxiv_ids),
        "select": "id,doi,title,abstract_inverted_index,referenced_works,locations",
        "per-page": IDS_PER_REQUEST,
    }
    response = requests.get("https://api.openalex.org/works", params=params, timeout=60)
    response.raise_for_status()
    return response.json()["results"]


def get_works_retrying(arxiv_ids: list[str]) -> list[dict]:
    """get_works, retrying a truncated response body up to MAX_RETRIES times."""
    for attempt in range(MAX_RETRIES):
        try:
            return get_works(arxiv_ids)
        except requests.JSONDecodeError:
            print(f"truncated response, retry {attempt + 1}", file=sys.stderr)
    return get_works(arxiv_ids)


def paper_row(arxiv_id: str, work: dict) -> dict:
    return {
        "arxiv_id": arxiv_id,
        "openalex_id": work["id"].removeprefix("https://openalex.org/"),
        "title": work["title"],
        "abstract": abstract_text(work["abstract_inverted_index"]),
        "referenced_works": [ref.removeprefix("https://openalex.org/") for ref in work["referenced_works"]],
    }


def fetch_openalex(arxiv_ids: list[str]) -> pd.DataFrame:
    """One row per id of arxiv_ids that OpenAlex has."""
    rows = {}
    for i in range(0, len(arxiv_ids), IDS_PER_REQUEST):
        batch = arxiv_ids[i : i + IDS_PER_REQUEST]
        for work in get_works_retrying(batch):
            for arxiv_id in arxiv_ids_of(work):
                if arxiv_id in batch:
                    rows[arxiv_id] = paper_row(arxiv_id, work)
    return pd.DataFrame(rows.values())


def fetch_month(epoch_papers: pd.DataFrame, month: str) -> pd.DataFrame:
    path = OPENALEX_DIR / f"{month}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    epoch_rows = epoch_papers.loc[epoch_papers["month"] == month, ["arxiv_id", "month", "field", "outcome"]]
    month_papers = epoch_rows.merge(fetch_openalex(epoch_rows["arxiv_id"].tolist()), on="arxiv_id", how="left")
    OPENALEX_DIR.mkdir(exist_ok=True)
    month_papers.to_parquet(path, index=False)
    return month_papers


def main():
    epoch_papers = pd.read_csv(EPOCH_PAPERS, dtype=str)
    for month in sys.argv[1:]:
        month_papers = fetch_month(epoch_papers, month)
        print(f"{month}: {month_papers['openalex_id'].notna().sum()}/{len(month_papers)} matched")


if __name__ == "__main__":
    main()
