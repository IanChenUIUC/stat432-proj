"""Usage: uv run python data/openai.py

Writes data/openai.parquet, one row per manuscript catalogued in data/openai-math/CONTENTS.md:
folder, family, discipline (overview.tex section), title, abstract (HTML tags removed, $`...`$ math as $...$),
month (YYYY-MM, from the folder name), refs (distinct \\cite keys across the folder's .tex
files, comments excluded) and embedding (SPECTER2, as in embed.py).
"""

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from embed import embed, load_specter2

HERE = Path(__file__).parent
REPO = HERE / "openai-math"

FAMILY = re.compile(r"^\*\*(\d{3})\. ")
MANUSCRIPT = re.compile(r"^&emsp;\[(.+)\]\(preprints/([^/]+)/")
SECTION = re.compile(r"\\cataloguesection\{([^}]*)\}")
RESULT = re.compile(r"\\resultentry\{(\d{3})\}")
CITE = re.compile(r"\\[A-Za-z]*cite[A-Za-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
COMMENT = re.compile(r"(?<!\\)%.*")
TAG = re.compile(r"<[^>]+>")
MATH = re.compile(r"\$`|`\$")
ISO_DATE = re.compile(r"(\d{4})-(\d{2})-\d{2}$")


def clean(text: str) -> str:
    return MATH.sub("$", TAG.sub("", text))


def disciplines() -> dict[str, str]:
    """family number -> discipline"""
    out, section = {}, None
    for line in (REPO / "overview.tex").read_text().splitlines():
        if m := SECTION.search(line):
            section = m.group(1)
        if m := RESULT.search(line):
            out[m.group(1)] = section
    return out


def manuscripts() -> list[dict]:
    rows, family, current = [], None, None
    for line in (REPO / "CONTENTS.md").read_text().splitlines():
        if m := FAMILY.match(line):
            family = m.group(1)
        elif m := MANUSCRIPT.match(line):
            current = {"folder": m.group(2), "family": family, "title": clean(m.group(1)), "abstract": []}
            rows.append(current)
        elif line.strip() == "</td>":
            current = None
        elif current is not None and line.strip():
            current["abstract"].append(clean(line.strip()))
    for r in rows:
        r["abstract"] = " ".join(r["abstract"])
    return rows


def refs(folder: str) -> int:
    keys = set()
    for tex in (REPO / "preprints" / folder).rglob("*.tex"):
        text = COMMENT.sub("", tex.read_text(errors="replace"))
        for group in CITE.findall(text):
            keys |= {k.strip() for k in group.split(",") if k.strip()}
    return len(keys)


def month(folder: str) -> str:
    """Folder names end in Month-D-YYYY, or YYYY-MM-DD."""
    if m := ISO_DATE.search(folder):
        return f"{m.group(1)}-{m.group(2)}"
    return datetime.strptime("-".join(folder.split("-")[-3:]), "%B-%d-%Y").strftime("%Y-%m")


if __name__ == "__main__":
    df = pd.DataFrame(manuscripts())
    df["discipline"] = df["family"].map(disciplines())
    df["month"] = df["folder"].map(month)
    df["refs"] = df["folder"].map(refs)

    tokenizer, model = load_specter2()
    texts = (df["title"] + tokenizer.sep_token + df["abstract"]).tolist()
    df["embedding"] = embed(tokenizer, model, texts)
    df.to_parquet(HERE / "openai.parquet", index=False)
    print(df.drop(columns="embedding").describe(include="all").T)
