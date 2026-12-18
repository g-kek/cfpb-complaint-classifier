from dataclasses import dataclass

import numpy as np

from multihop_graphrag.data import Article
from multihop_graphrag.text import count_tokens, split_sentences, truncate_tokens


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_id: int
    position: int
    sentence_start: int
    text: str
    sentences: tuple[str, ...]
    n_tokens: int

    @property
    def sentence_ids(self) -> range:
        return range(self.sentence_start, self.sentence_start + len(self.sentences))


def pack_sentences(sentences: list[str], max_tokens: int) -> list[list[str]]:
    groups = []
    current = []
    current_tokens = 0

    for sentence in sentences:
        tokens = count_tokens(sentence)

        if tokens > max_tokens:
            sentence = truncate_tokens(sentence, max_tokens)
            tokens = max_tokens

        if current and current_tokens + tokens > max_tokens:
            groups.append(current)
            current = []
            current_tokens = 0

        current.append(sentence)
        current_tokens += tokens

    if current:
        groups.append(current)

    return groups


def chunk_corpus(corpus: list[Article], max_tokens: int) -> list[Chunk]:
    chunks = []

    for article in corpus:
        groups = pack_sentences(split_sentences(article.body), max_tokens)
        sentence_start = 0

        for position, sentences in enumerate(groups):
            text = " ".join(sentences)
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    doc_id=article.doc_id,
                    position=position,
                    sentence_start=sentence_start,
                    text=text,
                    sentences=tuple(sentences),
                    n_tokens=count_tokens(text),
                )
            )
            sentence_start += len(sentences)

    return chunks


class Collection:
    def __init__(self, articles: list[Article], chunk_tokens: int):
        self.articles = articles
        self.chunk_tokens = chunk_tokens
        self.chunks = chunk_corpus(articles, chunk_tokens)
        self.doc_of_chunk = np.array([chunk.doc_id for chunk in self.chunks])

    @property
    def name(self) -> str:
        return f"chunks{self.chunk_tokens}"

    def article_of(self, chunk: Chunk) -> Article:
        return self.articles[chunk.doc_id]

    def indexed_texts(self) -> list[str]:
        return [
            f"{self.article_of(chunk).header}\n{chunk.text}" for chunk in self.chunks
        ]
