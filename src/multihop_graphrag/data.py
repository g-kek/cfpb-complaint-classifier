import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from multihop_graphrag.config import (
    CORPUS_FILE,
    DATA_DIR,
    DATASET_URL,
    DEV_FRACTION,
    QUERIES_FILE,
    SPLIT_SEED,
)

QUERY_TYPES = ("inference_query", "comparison_query", "temporal_query", "null_query")


@dataclass(frozen=True)
class Article:
    doc_id: int
    title: str
    source: str
    category: str
    published: date
    url: str
    author: str | None
    body: str

    @property
    def header(self) -> str:
        return f"{self.title} ({self.source}, {self.published.isoformat()})"


@dataclass(frozen=True)
class Evidence:
    doc_id: int
    fact: str


@dataclass(frozen=True)
class Query:
    qid: int
    text: str
    answer: str
    qtype: str
    evidence: tuple[Evidence, ...]

    @property
    def gold_docs(self) -> frozenset[int]:
        return frozenset(item.doc_id for item in self.evidence)

    @property
    def is_null(self) -> bool:
        return not self.evidence


def download_dataset(target_dir: Path = DATA_DIR) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    for name in (CORPUS_FILE.name, QUERIES_FILE.name):
        target = target_dir / name

        if not target.exists():
            urllib.request.urlretrieve(f"{DATASET_URL}/{name}", target)


def parse_date(value: str) -> date:
    return datetime.fromisoformat(value).date()


def load_corpus(path: Path = CORPUS_FILE) -> list[Article]:
    records = json.loads(path.read_text())

    return [
        Article(
            doc_id=doc_id,
            title=record["title"],
            source=record["source"],
            category=record["category"],
            published=parse_date(record["published_at"]),
            url=record["url"],
            author=record["author"],
            body=record["body"],
        )
        for doc_id, record in enumerate(records)
    ]


def load_queries(corpus: list[Article], path: Path = QUERIES_FILE) -> list[Query]:
    records = json.loads(path.read_text())
    doc_by_url = {article.url: article.doc_id for article in corpus}
    queries = []

    for qid, record in enumerate(records):
        evidence = tuple(
            Evidence(doc_id=doc_by_url[item["url"]], fact=item["fact"])
            for item in record["evidence_list"]
        )
        queries.append(
            Query(
                qid=qid,
                text=record["query"],
                answer=record["answer"],
                qtype=record["question_type"],
                evidence=evidence,
            )
        )

    return queries


def split_queries(
    queries: list[Query],
    dev_fraction: float = DEV_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict[str, list[Query]]:
    by_type = defaultdict(list)

    for query in queries:
        by_type[query.qtype].append(query)

    rng = random.Random(seed)
    split = {"dev": [], "test": []}

    for qtype in QUERY_TYPES:
        group = sorted(by_type[qtype], key=lambda query: query.qid)
        rng.shuffle(group)
        cut = round(len(group) * dev_fraction)
        split["dev"].extend(group[:cut])
        split["test"].extend(group[cut:])

    for name in split:
        split[name].sort(key=lambda query: query.qid)

    return split


@dataclass
class Dataset:
    corpus: list[Article]
    queries: list[Query]
    split: dict[str, list[Query]]

    @classmethod
    def load(cls) -> "Dataset":
        download_dataset()
        corpus = load_corpus()
        queries = load_queries(corpus)

        return cls(corpus=corpus, queries=queries, split=split_queries(queries))
