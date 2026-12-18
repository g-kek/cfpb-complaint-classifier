from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

from multihop_graphrag.config import SPACY_MODEL
from multihop_graphrag.data import Article
from multihop_graphrag.text import split_sentences

ENTITY_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "NORP",
    "FAC",
    "LAW",
}

PIPELINE_EXCLUDE = ["parser", "lemmatizer", "tagger", "attribute_ruler"]


def load_nlp() -> spacy.Language:
    return spacy.load(SPACY_MODEL, exclude=PIPELINE_EXCLUDE)


def extract_mentions(corpus: list[Article], batch_size: int = 512) -> pd.DataFrame:
    nlp = load_nlp()
    records = []
    items = [
        (article.doc_id, index, sentence)
        for article in corpus
        for index, sentence in enumerate(split_sentences(article.body))
    ]
    docs = nlp.pipe((sentence for _, _, sentence in items), batch_size=batch_size)

    pairs = tqdm(zip(items, docs, strict=False), total=len(items), desc="ner")

    for (doc_id, index, _), doc in pairs:
        for entity in doc.ents:
            if entity.label_ in ENTITY_LABELS:
                records.append((doc_id, index, entity.text, entity.label_))

    return pd.DataFrame(records, columns=["doc_id", "sentence", "text", "label"])


def load_or_extract_mentions(corpus: list[Article], path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)

    mentions = extract_mentions(corpus)
    mentions.to_parquet(path, index=False)

    return mentions
