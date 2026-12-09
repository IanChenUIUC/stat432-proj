"""Usage: uv run python data/embed.py

Writes data/embeddings.parquet: arxiv_id, embedding (768 floats), for the papers of
data/sample.parquet. Embeds title [SEP] abstract with SPECTER2's proximity adapter.
"""

from pathlib import Path

import pandas as pd
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

DATA_DIR = Path(__file__).parent
BATCH_SIZE = 32


def load_specter2():
    tokenizer = AutoTokenizer.from_pretrained("allenai/specter2_base")
    model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
    model.load_adapter("allenai/specter2", source="hf", load_as="specter2")
    model.set_active_adapters("specter2")
    return tokenizer, model.eval()


def embed(tokenizer, model, texts: list[str]) -> list[list[float]]:
    """CLS vector of each text."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(
            texts[i : i + BATCH_SIZE],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        with torch.no_grad():
            vectors.append(model(**batch).last_hidden_state[:, 0, :])
    return torch.cat(vectors).tolist()


def main():
    tokenizer, model = load_specter2()
    sample = pd.read_parquet(DATA_DIR / "sample.parquet")
    texts = (sample["title"] + tokenizer.sep_token + sample["abstract"]).tolist()
    embeddings = pd.DataFrame({"arxiv_id": sample["arxiv_id"], "embedding": embed(tokenizer, model, texts)})
    embeddings.to_parquet(DATA_DIR / "embeddings.parquet", index=False)
    print(f"embedded: {len(embeddings)}")


if __name__ == "__main__":
    main()
