import re
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from multihop_graphrag.retrieval.pipeline import QueryFeatures
from multihop_graphrag.retrieval.query import QueryAnalysis, QueryAnalyzer

OUTLET_NOUN = (
    r"(?:article|report|piece|story|coverage|analysis|publication|feature|"
    r"investigation|column|op-ed|interview)s?"
)
NAME = r"((?:[Tt]he\s+)?[A-Z][\w.&'’-]*(?:\s+(?:of\s+)?[A-Z][\w.&'’-]*){0,4})"
OUTLET_PATTERNS = [
    re.compile(
        rf"\b{OUTLET_NOUN}\s+(?:by|from|in|on|published by)\s+(?:an?\s+)?{NAME}"
    ),
    re.compile(rf"{NAME}(?:['’]s)?\s+{OUTLET_NOUN}\b"),
    re.compile(rf"\b(?:reported by|according to|published by|featured in)\s+{NAME}"),
]

FEATURE_NAMES = (
    "has_source",
    "sources",
    "unknown_entities",
    "unknown_outlets",
    "known_outlets",
    "linked_entities",
    "lexical_max",
    "dense_max",
)


def outlet_mentions(text: str) -> list[str]:
    names = []

    for pattern in OUTLET_PATTERNS:
        for match in pattern.finditer(text):
            name = re.sub(r"^[Tt]he\s+", "", match.group(1)).strip()

            if name and name not in names:
                names.append(name)

    return names


def count_outlets(analysis: QueryAnalysis, analyzer: QueryAnalyzer) -> tuple[int, int]:
    known = unknown = 0

    for name in outlet_mentions(analysis.text):
        if analyzer.find_sources(name) or name.lower() in analyzer.alias_sources:
            known += 1
        else:
            unknown += 1

    return known, unknown


def gate_features(features: QueryFeatures, analyzer: QueryAnalyzer) -> np.ndarray:
    rows = []
    dense = features.dense

    for row, analysis in enumerate(features.analyses):
        known, unknown = count_outlets(analysis, analyzer)
        rows.append(
            [
                float(bool(analysis.sources)),
                len(analysis.sources),
                len(analysis.unknown_entities),
                unknown,
                known,
                len(analysis.entities),
                float(features.lexical[row].max()),
                float(dense[row].max()) if dense is not None else 0.0,
            ]
        )

    return np.array(rows)


@dataclass
class NullGate:
    model: Pipeline
    threshold: float

    @classmethod
    def fit(
        cls,
        matrix: np.ndarray,
        is_null: np.ndarray,
        max_false_abstain: float = 0.01,
    ) -> "NullGate":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        )
        probabilities = cross_val_predict(
            model, matrix, is_null, cv=5, method="predict_proba"
        )[:, 1]
        answerable = np.sort(probabilities[~is_null])
        cut = int(np.ceil((1 - max_false_abstain) * len(answerable))) - 1
        threshold = float(answerable[min(cut, len(answerable) - 1)])
        model.fit(matrix, is_null)

        return cls(model=model, threshold=threshold)

    def probabilities(self, matrix: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(matrix)[:, 1]

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        return self.probabilities(matrix) > self.threshold
