from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from multihop_graphrag.chunking import Collection
from multihop_graphrag.retrieval.dense import DenseScorer


@dataclass
class SentenceQuery:
    lexical: np.ndarray
    embedding: np.ndarray | None


def normalize(values: np.ndarray) -> np.ndarray:
    span = values.max() - values.min()

    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


class SentenceSelector:
    def __init__(
        self,
        collection: Collection,
        dense: DenseScorer | None = None,
        cache_path: Path | None = None,
        dense_weight: float = 0.5,
    ):
        self.collection = collection
        self.dense = dense
        self.dense_weight = dense_weight
        self.sentences = []
        self.doc_sentences = defaultdict(list)

        for chunk in collection.chunks:
            for sentence in chunk.sentences:
                self.doc_sentences[chunk.doc_id].append(len(self.sentences))
                self.sentences.append(sentence)

        self.stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(
            self.sentences,
            stopwords="en",
            stemmer=self.stemmer,
            show_progress=False,
        )
        self.model = bm25s.BM25()
        self.model.index(tokens, show_progress=False)
        self.embeddings = self._embeddings(cache_path)

    def _embeddings(self, cache_path: Path | None) -> np.ndarray | None:
        if self.dense is None:
            return None

        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)

        embeddings = self.dense.encode(self.sentences)

        if cache_path is not None:
            np.save(cache_path, embeddings)

        return embeddings

    def score(self, queries: list[str]) -> list[SentenceQuery]:
        tokenized = bm25s.tokenize(
            queries,
            stopwords="en",
            stemmer=self.stemmer,
            return_ids=False,
            show_progress=False,
        )
        embeddings = (
            self.dense.encode_queries(queries)
            if self.embeddings is not None
            else [None] * len(queries)
        )

        return [
            SentenceQuery(self.model.get_scores(tokens), embedding)
            for tokens, embedding in zip(tokenized, embeddings, strict=True)
        ]

    def doc_scores(self, query: SentenceQuery, doc_id: int) -> np.ndarray:
        indices = self.doc_sentences[doc_id]
        scores = normalize(query.lexical[indices])

        if query.embedding is not None and self.dense_weight:
            similarity = self.embeddings[indices] @ query.embedding
            scores = scores + self.dense_weight * normalize(similarity)

        return scores

    def select(
        self,
        query: SentenceQuery,
        chunk_ids: list[int],
        per_doc: int,
        window: int = 0,
    ) -> dict[int, str]:
        texts = {}

        for chunk_id in chunk_ids:
            doc_id = self.collection.chunks[chunk_id].doc_id
            indices = self.doc_sentences[doc_id]
            best = np.argsort(-self.doc_scores(query, doc_id), kind="stable")[:per_doc]
            keep = {
                neighbour
                for position in best
                for neighbour in range(position - window, position + window + 1)
                if 0 <= neighbour < len(indices)
            }
            texts[chunk_id] = " ".join(
                self.sentences[indices[position]] for position in sorted(keep)
            )

        return texts
