from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "

QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": BGE_INSTRUCTION,
    "BAAI/bge-base-en-v1.5": BGE_INSTRUCTION,
    "BAAI/bge-large-en-v1.5": BGE_INSTRUCTION,
    "intfloat/e5-base-v2": "query: ",
}

DOCUMENT_PREFIXES = {
    "intfloat/e5-base-v2": "passage: ",
}


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=4)
def load_encoder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=device())


def model_slug(model_name: str) -> str:
    return model_name.split("/")[-1].replace(".", "-")


class DenseScorer:
    def __init__(
        self,
        texts: list[str],
        model_name: str,
        cache_path: Path | None = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.name = f"dense-{model_slug(model_name)}"
        self.batch_size = batch_size
        self.encoder = load_encoder(model_name)
        self.documents = self._document_embeddings(texts, cache_path)

    def encode(self, texts: list[str], prefix: str = "") -> np.ndarray:
        embeddings = self.encoder.encode(
            [prefix + text for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1000,
        )

        return embeddings.astype(np.float32)

    def _document_embeddings(
        self, texts: list[str], cache_path: Path | None
    ) -> np.ndarray:
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)

        embeddings = self.encode(texts, DOCUMENT_PREFIXES.get(self.model_name, ""))

        if cache_path is not None:
            np.save(cache_path, embeddings)

        return embeddings

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self.encode(queries, QUERY_PREFIXES.get(self.model_name, ""))

    def score(self, queries: list[str]) -> np.ndarray:
        return self.encode_queries(queries) @ self.documents.T
