from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from multihop_graphrag.retrieval.dense import device


class Reranker:
    def __init__(self, model_name: str, texts: list[str], batch_size: int = 32):
        self.model = CrossEncoder(model_name, device=device(), max_length=512)
        self.texts = texts
        self.batch_size = batch_size

    def rerank(
        self,
        queries: list[str],
        candidates: list[list[int]],
        cache_path: Path | None = None,
    ) -> list[list[int]]:
        if cache_path is not None and cache_path.exists():
            scores = np.load(cache_path)
        else:
            pairs = [
                (query, self.texts[chunk_id])
                for query, items in zip(queries, candidates, strict=True)
                for chunk_id in items
            ]
            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=True,
            )
            scores = np.asarray(scores).reshape(len(queries), -1)

            if cache_path is not None:
                np.save(cache_path, scores)

        return [
            [items[position] for position in np.argsort(-row, kind="stable")]
            for items, row in zip(candidates, scores, strict=True)
        ]
