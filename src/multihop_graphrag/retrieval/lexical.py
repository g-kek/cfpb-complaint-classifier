import bm25s
import numpy as np
import Stemmer


class BM25Scorer:
    name = "bm25"

    def __init__(self, texts: list[str]):
        self.stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(
            texts,
            stopwords="en",
            stemmer=self.stemmer,
            show_progress=False,
        )
        self.model = bm25s.BM25()
        self.model.index(tokens, show_progress=False)

    def score(self, queries: list[str]) -> np.ndarray:
        tokenized = bm25s.tokenize(
            queries,
            stopwords="en",
            stemmer=self.stemmer,
            return_ids=False,
            show_progress=False,
        )

        return np.vstack([self.model.get_scores(tokens) for tokens in tokenized])
