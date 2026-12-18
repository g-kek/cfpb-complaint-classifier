from dataclasses import dataclass, field

import pandas as pd

from multihop_graphrag.chunking import Collection
from multihop_graphrag.data import Query
from multihop_graphrag.retrieval.context import ContextBuilder
from multihop_graphrag.text import normalize_for_match

K_VALUES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)


@dataclass
class RetrievalRun:
    method: str
    rankings: list[list[int]]
    abstained: list[bool] = field(default_factory=list)
    overhead_tokens: list[int] = field(default_factory=list)
    texts: list[dict[int, str]] = field(default_factory=list)
    family: str = "baseline"


class Evaluator:
    def __init__(self, collection: Collection, k_values: tuple[int, ...] = K_VALUES):
        self.collection = collection
        self.builder = ContextBuilder(collection)
        self.k_values = k_values
        self.facts = {}

    def _fact(self, fact: str) -> str:
        if fact not in self.facts:
            self.facts[fact] = normalize_for_match(fact)

        return self.facts[fact]

    def evidence_recall(
        self,
        query: Query,
        chunk_ids: list[int],
        texts: dict[int, str] | None,
    ) -> float:
        parts = {}

        for chunk_id in chunk_ids:
            chunk = self.collection.chunks[chunk_id]
            text = chunk.text if texts is None else texts.get(chunk_id, "")
            parts.setdefault(chunk.doc_id, []).append((chunk.position, text))

        documents = {
            doc_id: normalize_for_match(" ".join(text for _, text in sorted(items)))
            for doc_id, items in parts.items()
        }
        covered = sum(
            self._fact(item.fact) in documents.get(item.doc_id, "")
            for item in query.evidence
        )

        return covered / len(query.evidence)

    def evaluate(self, run: RetrievalRun, queries: list[Query]) -> pd.DataFrame:
        rows = []
        doc_of_chunk = self.collection.doc_of_chunk

        for index, query in enumerate(queries):
            ranking = list(run.rankings[index])
            abstained = bool(run.abstained[index]) if run.abstained else False
            overhead = int(run.overhead_tokens[index]) if run.overhead_tokens else 0
            texts = run.texts[index] if run.texts else None
            gold = query.gold_docs
            first_hit = next(
                (
                    rank
                    for rank, chunk_id in enumerate(ranking, 1)
                    if doc_of_chunk[chunk_id] in gold
                ),
                None,
            )

            for k in self.k_values:
                selected = [] if abstained else ranking[:k]
                tokens = overhead

                if not abstained:
                    tokens += self.builder.prompt_tokens(query.text, selected, texts)

                row = {
                    "method": run.method,
                    "family": run.family,
                    "qid": query.qid,
                    "qtype": query.qtype,
                    "k": k,
                    "tokens": tokens,
                    "abstained": abstained,
                    "is_null": query.is_null,
                }

                if not query.is_null:
                    found = gold & {
                        int(doc_of_chunk[chunk_id]) for chunk_id in selected
                    }
                    reached = first_hit is not None and first_hit <= k and not abstained
                    row.update(
                        recall=len(found) / len(gold),
                        hit=float(bool(found)),
                        full=float(found == gold),
                        mrr=1 / first_hit if reached else 0.0,
                        evidence=self.evidence_recall(query, selected, texts),
                    )

                rows.append(row)

        return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["method", "family", "k"]
    answerable = frame[~frame["is_null"]]
    null = frame[frame["is_null"]]

    quality = answerable.groupby(keys)[
        ["recall", "hit", "full", "mrr", "evidence"]
    ].mean()
    tokens = frame.groupby(keys)["tokens"].mean()
    summary = quality.join(tokens)
    summary["false_abstain"] = answerable.groupby(keys)["abstained"].mean()

    if not null.empty:
        summary["null_abstain"] = null.groupby(keys)["abstained"].mean()
        summary["null_tokens"] = null.groupby(keys)["tokens"].mean()

    return summary.reset_index()


def summarize_by_type(frame: pd.DataFrame) -> pd.DataFrame:
    answerable = frame[~frame["is_null"]]
    keys = ["method", "k", "qtype"]

    return (
        answerable.groupby(keys)[["recall", "hit", "full", "mrr", "evidence", "tokens"]]
        .mean()
        .reset_index()
    )
