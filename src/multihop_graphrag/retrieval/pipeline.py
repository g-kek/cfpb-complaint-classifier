from dataclasses import dataclass, field

import numpy as np

from multihop_graphrag.chunking import Collection
from multihop_graphrag.evaluation.runner import RetrievalRun
from multihop_graphrag.graph.index import GraphIndex
from multihop_graphrag.retrieval.compression import SentenceSelector
from multihop_graphrag.retrieval.dense import DenseScorer
from multihop_graphrag.retrieval.fusion import minmax
from multihop_graphrag.retrieval.lexical import BM25Scorer
from multihop_graphrag.retrieval.query import QueryAnalysis, QueryAnalyzer

CANDIDATE_DEPTH = 400
MAX_RESULTS = 20


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    family: str = "graphrag"
    lexical: float = 1.0
    dense: float = 0.0
    source: float = 0.0
    date: float = 0.0
    entity: float = 0.0
    per_doc: int | None = None
    sentences: int | None = None
    window: int = 0
    gate: bool = False


@dataclass
class QueryFeatures:
    queries: list[str]
    analyses: list[QueryAnalysis]
    lexical: np.ndarray
    dense: np.ndarray | None
    source: np.ndarray
    date: np.ndarray
    entity: np.ndarray
    sentence_scores: list[np.ndarray] = field(default_factory=list)


class HybridRetriever:
    def __init__(
        self,
        collection: Collection,
        lexical: BM25Scorer,
        index: GraphIndex,
        analyzer: QueryAnalyzer,
        dense: DenseScorer | None = None,
        selector: SentenceSelector | None = None,
    ):
        self.collection = collection
        self.lexical = lexical
        self.dense = dense
        self.index = index
        self.analyzer = analyzer
        self.selector = selector
        articles = collection.articles
        doc_of_chunk = collection.doc_of_chunk
        self.chunk_source = np.array([articles[doc].source for doc in doc_of_chunk])
        self.chunk_date = np.array([articles[doc].published for doc in doc_of_chunk])
        self.chunk_entity = (index.chunk_entity > 0).astype(np.float32).tocsc()

    def graph_features(self, analyses: list[QueryAnalysis]) -> tuple[np.ndarray, ...]:
        shape = (len(analyses), len(self.collection.chunks))
        source = np.zeros(shape, dtype=np.float32)
        date = np.zeros(shape, dtype=np.float32)
        entity = np.zeros(shape, dtype=np.float32)

        for row, analysis in enumerate(analyses):
            if analysis.sources:
                source[row] = np.isin(self.chunk_source, analysis.sources)

            if analysis.dates:
                date[row] = np.isin(self.chunk_date, analysis.dates)

            entities = [
                entity_id
                for entity_id in analysis.entities
                if self.index.entity_df[entity_id] > 0
            ]

            if entities:
                weights = self.index.idf[entities]
                entity[row] = self.chunk_entity[:, entities] @ weights / weights.sum()

        return source, date, entity

    def features(self, queries: list[str]) -> QueryFeatures:
        analyses = self.analyzer.analyze_many(queries)
        source, date, entity = self.graph_features(analyses)
        dense = None if self.dense is None else self.dense.score(queries)
        sentence_scores = [] if self.selector is None else self.selector.score(queries)

        return QueryFeatures(
            queries=queries,
            analyses=analyses,
            lexical=self.lexical.score(queries),
            dense=dense,
            source=source,
            date=date,
            entity=entity,
            sentence_scores=sentence_scores,
        )

    def scores(self, config: PipelineConfig, features: QueryFeatures) -> np.ndarray:
        scores = config.lexical * minmax(features.lexical)

        if config.dense and features.dense is not None:
            scores = scores + config.dense * minmax(features.dense)

        if config.source:
            scores = scores + config.source * features.source

        if config.date:
            scores = scores + config.date * features.date

        if config.entity:
            scores = scores + config.entity * features.entity

        return scores

    def select(self, scores: np.ndarray, per_doc: int | None) -> list[list[int]]:
        depth = min(CANDIDATE_DEPTH, scores.shape[1])
        candidates = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
        rankings = []

        for row, items in enumerate(candidates):
            ordered = items[np.argsort(-scores[row, items], kind="stable")]

            if per_doc is None:
                rankings.append(ordered[:MAX_RESULTS].tolist())
                continue

            taken = {}
            selected = []

            for chunk_id in ordered:
                doc_id = self.collection.doc_of_chunk[chunk_id]

                if taken.get(doc_id, 0) < per_doc:
                    taken[doc_id] = taken.get(doc_id, 0) + 1
                    selected.append(int(chunk_id))

                if len(selected) == MAX_RESULTS:
                    break

            rankings.append(selected)

        return rankings

    def run(
        self,
        config: PipelineConfig,
        features: QueryFeatures,
        abstained: list[bool] | None = None,
    ) -> RetrievalRun:
        rankings = self.select(self.scores(config, features), config.per_doc)
        texts = []

        if config.sentences:
            texts = [
                self.selector.select(
                    features.sentence_scores[row],
                    ranking,
                    per_doc=config.sentences,
                    window=config.window,
                )
                for row, ranking in enumerate(rankings)
            ]

        return RetrievalRun(
            method=config.name,
            family=config.family,
            rankings=rankings,
            abstained=list(abstained) if config.gate and abstained is not None else [],
            texts=texts,
        )
