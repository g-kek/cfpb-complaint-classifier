import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import pandas as pd

from multihop_graphrag.data import Article
from multihop_graphrag.graph.entities import (
    EntityTable,
    Gazetteer,
    entity_key,
    is_valid_key,
    merge_surface_forms,
)
from multihop_graphrag.graph.llm_extraction import WindowExtraction
from multihop_graphrag.text import split_sentences

PERSON_KINDS = {"PERSON", "person"}
MAX_ENTITIES_PER_SENTENCE = 10


@dataclass
class KnowledgeGraph:
    name: str
    entities: EntityTable
    mentions: pd.DataFrame
    relations: pd.DataFrame
    stats: dict = field(default_factory=dict)

    def entity_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "entity_id": range(len(self.entities)),
                "key": self.entities.keys,
                "name": self.entities.names,
                "kind": self.entities.kinds,
            }
        )
        counts = self.mentions.groupby("entity_id").size()
        frame["mentions"] = frame["entity_id"].map(counts).fillna(0).astype(int)

        return frame

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.entity_frame().to_parquet(directory / "entities.parquet", index=False)
        self.mentions.to_parquet(directory / "mentions.parquet", index=False)
        self.relations.to_parquet(directory / "relations.parquet", index=False)
        aliases = pd.DataFrame(
            list(self.entities.aliases.items()), columns=["alias", "entity_id"]
        )
        aliases.to_parquet(directory / "aliases.parquet", index=False)
        (directory / "stats.json").write_text(json.dumps(self.stats, indent=2))

    @classmethod
    def load(cls, directory: Path, name: str) -> "KnowledgeGraph":
        entities = pd.read_parquet(directory / "entities.parquet")
        aliases = pd.read_parquet(directory / "aliases.parquet")
        table = EntityTable(
            keys=entities["key"].tolist(),
            names=entities["name"].tolist(),
            kinds=entities["kind"].tolist(),
            aliases=dict(zip(aliases["alias"], aliases["entity_id"], strict=True)),
        )

        return cls(
            name=name,
            entities=table,
            mentions=pd.read_parquet(directory / "mentions.parquet"),
            relations=pd.read_parquet(directory / "relations.parquet"),
            stats=json.loads((directory / "stats.json").read_text()),
        )


def is_suffix(short: str, long: str) -> bool:
    short_tokens = short.split()
    long_tokens = long.split()

    return (
        len(short_tokens) < len(long_tokens)
        and long_tokens[-len(short_tokens) :] == short_tokens
    )


def resolve_document_surnames(frame: pd.DataFrame) -> pd.Series:
    keys = frame["key"].copy()

    for _, group in frame.groupby("doc_id"):
        full_names = {
            key
            for key, label in zip(group["key"], group["label"], strict=True)
            if label in PERSON_KINDS and len(key.split()) > 1
        }

        if not full_names:
            continue

        for index, key in group["key"].items():
            candidates = [name for name in full_names if is_suffix(key, name)]

            if len(candidates) == 1:
                keys.at[index] = candidates[0]

    return keys


def global_surname_aliases(key_counts: Counter, key_kinds: dict[str, Counter]) -> dict:
    persons = [
        key
        for key in key_counts
        if len(key.split()) > 1 and key_kinds[key].most_common(1)[0][0] in PERSON_KINDS
    ]
    by_last = defaultdict(list)

    for key in persons:
        by_last[key.split()[-1]].append(key)

    mapping = {}

    for key in key_counts:
        if key_kinds[key].most_common(1)[0][0] not in PERSON_KINDS:
            continue

        candidates = [
            name for name in by_last.get(key.split()[-1], []) if is_suffix(key, name)
        ]

        if candidates:
            mapping[key] = max(candidates, key=key_counts.get)

    return mapping


def build_entity_table(frame: pd.DataFrame) -> tuple[EntityTable, pd.DataFrame, dict]:
    key_counts = Counter(frame["key"])
    key_kinds = defaultdict(Counter)

    for key, label in zip(frame["key"], frame["label"], strict=True):
        key_kinds[key][label] += 1

    surname_map = global_surname_aliases(key_counts, key_kinds)
    frame = frame.assign(key=frame["key"].map(lambda key: surname_map.get(key, key)))

    surface = defaultdict(Counter)
    kinds = defaultdict(Counter)

    for key, text, label in zip(
        frame["key"], frame["text"], frame["label"], strict=True
    ):
        surface[key][text] += 1
        kinds[key][label] += 1

    table = merge_surface_forms(surface, kinds)

    for alias, target in surname_map.items():
        if alias not in table.aliases:
            table.aliases[alias] = table.aliases[target]

    frame = frame.assign(entity_id=frame["key"].map(table.aliases))
    stats = {
        "surface_forms": int(len(key_counts)),
        "surname_merges": len(surname_map),
        "canonical_entities": len(table),
    }

    return table, frame, stats


def cooccurrence_relations(mentions: pd.DataFrame) -> pd.DataFrame:
    weights = Counter()

    for _, group in mentions.groupby(["doc_id", "sentence"]):
        entity_ids = sorted(set(group["entity_id"]))

        if len(entity_ids) > MAX_ENTITIES_PER_SENTENCE:
            continue

        for head, tail in combinations(entity_ids, 2):
            weights[(head, tail)] += 1

    return pd.DataFrame(
        [(head, tail, "co-occurs", weight) for (head, tail), weight in weights.items()],
        columns=["head", "tail", "relation", "weight"],
    )


def build_ner_graph(raw_mentions: pd.DataFrame) -> KnowledgeGraph:
    frame = raw_mentions.assign(key=raw_mentions["text"].map(entity_key))
    frame = frame[frame["key"].map(is_valid_key)].reset_index(drop=True)
    frame = frame.assign(key=resolve_document_surnames(frame))
    table, frame, stats = build_entity_table(frame)
    mentions = frame[["entity_id", "doc_id", "sentence"]].astype(int)
    relations = cooccurrence_relations(mentions)

    stats = {
        "builder": "spacy-ner",
        "llm_prompt_tokens": 0,
        "llm_completion_tokens": 0,
        "raw_mentions": int(len(raw_mentions)),
        "valid_mentions": int(len(frame)),
        **stats,
        "relations": int(len(relations)),
    }

    return KnowledgeGraph("ner", table, mentions, relations, stats)


def build_llm_graph(
    extractions: list[WindowExtraction],
    corpus: list[Article],
) -> KnowledgeGraph:
    records = []

    for item in extractions:
        for entity in item.entities:
            records.append((item.doc_id, entity.name, entity.kind))

    frame = pd.DataFrame(records, columns=["doc_id", "text", "label"])
    frame = frame.assign(key=frame["text"].map(entity_key))
    frame = frame[frame["key"].map(is_valid_key)].reset_index(drop=True)
    table, frame, stats = build_entity_table(frame)

    mention_rows = []

    for doc_id, group in frame.groupby("doc_id"):
        aliases = {
            alias: entity_id
            for alias, entity_id in table.aliases.items()
            if entity_id in set(group["entity_id"])
        }

        for entity_id in set(group["entity_id"]):
            key = table.keys[entity_id]

            if table.kinds[entity_id] in PERSON_KINDS and len(key.split()) > 1:
                aliases.setdefault(key.split()[-1], entity_id)

        gazetteer = Gazetteer(aliases)

        for index, sentence in enumerate(split_sentences(corpus[doc_id].body)):
            for entity_id, _, _ in gazetteer.find(sentence):
                mention_rows.append((entity_id, doc_id, index))

    mentions = pd.DataFrame(mention_rows, columns=["entity_id", "doc_id", "sentence"])

    relation_weights = Counter()

    for item in extractions:
        for relation in item.relations:
            head = table.aliases.get(entity_key(relation.source))
            tail = table.aliases.get(entity_key(relation.target))

            if head is not None and tail is not None and head != tail:
                relation_weights[(head, tail, relation.relation.lower())] += 1

    relations = pd.DataFrame(
        [
            (head, tail, name, weight)
            for (head, tail, name), weight in relation_weights.items()
        ],
        columns=["head", "tail", "relation", "weight"],
    )

    stats = {
        "builder": "llm",
        "llm_prompt_tokens": sum(item.prompt_tokens for item in extractions),
        "llm_completion_tokens": sum(item.completion_tokens for item in extractions),
        "documents": len({item.doc_id for item in extractions}),
        "raw_mentions": int(len(records)),
        "valid_mentions": int(len(frame)),
        **stats,
        "text_mentions": int(len(mentions)),
        "relations": int(len(relations)),
    }

    return KnowledgeGraph("llm", table, mentions, relations, stats)
