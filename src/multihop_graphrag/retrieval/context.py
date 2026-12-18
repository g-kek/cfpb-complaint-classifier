from collections import OrderedDict
from functools import lru_cache

from multihop_graphrag.chunking import Collection
from multihop_graphrag.data import Article
from multihop_graphrag.text import count_tokens

ANSWER_PROMPT = """Answer the question using only the news excerpts below. \
If they do not contain the answer, reply "Insufficient information."

{context}

Question: {question}
Answer:"""

HEADER_OVERHEAD = 4
SEPARATOR_TOKENS = 1


@lru_cache(maxsize=500_000)
def cached_tokens(text: str) -> int:
    return count_tokens(text)


class ContextBuilder:
    def __init__(self, collection: Collection):
        self.collection = collection
        self.template_tokens = count_tokens(
            ANSWER_PROMPT.format(context="", question="")
        )

    def groups(
        self,
        chunk_ids: list[int],
        texts: dict[int, str] | None = None,
    ) -> list[tuple[Article, list[str]]]:
        by_doc = OrderedDict()

        for chunk_id in chunk_ids:
            chunk = self.collection.chunks[chunk_id]
            by_doc.setdefault(chunk.doc_id, []).append(chunk)

        groups = []

        for doc_id, chunks in by_doc.items():
            parts = []

            for chunk in sorted(chunks, key=lambda item: item.position):
                text = chunk.text if texts is None else texts.get(chunk.chunk_id, "")

                if text:
                    parts.append(text)

            if parts:
                groups.append((self.collection.articles[doc_id], parts))

        return groups

    def render(self, chunk_ids: list[int], texts: dict[int, str] | None = None) -> str:
        blocks = [
            f"[{index}] {article.header}\n" + "\n".join(parts)
            for index, (article, parts) in enumerate(self.groups(chunk_ids, texts), 1)
        ]

        return "\n\n".join(blocks)

    def count(self, chunk_ids: list[int], texts: dict[int, str] | None = None) -> int:
        total = 0

        for article, parts in self.groups(chunk_ids, texts):
            total += cached_tokens(article.header) + HEADER_OVERHEAD
            total += sum(cached_tokens(part) + SEPARATOR_TOKENS for part in parts)

        return total

    def prompt_tokens(
        self,
        question: str,
        chunk_ids: list[int],
        texts: dict[int, str] | None = None,
    ) -> int:
        return (
            self.template_tokens
            + cached_tokens(question)
            + self.count(chunk_ids, texts)
        )

    def prompt(self, question: str, chunk_ids: list[int], texts=None) -> str:
        return ANSWER_PROMPT.format(
            context=self.render(chunk_ids, texts),
            question=question,
        )
