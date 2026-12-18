import numpy as np

from multihop_graphrag.graph.index import GraphIndex
from multihop_graphrag.retrieval.query import QueryAnalysis, QueryAnalyzer


class GraphScorer:
    def __init__(
        self,
        index: GraphIndex,
        analyzer: QueryAnalyzer,
        entity_weight: float = 1.0,
        source_weight: float = 0.5,
        date_weight: float = 0.5,
        damping: float = 0.5,
        batch_size: int = 128,
    ):
        self.index = index
        self.analyzer = analyzer
        self.entity_weight = entity_weight
        self.source_weight = source_weight
        self.date_weight = date_weight
        self.damping = damping
        self.batch_size = batch_size
        self.name = f"graph-{index.graph.name}"

    def seed_vector(self, analysis: QueryAnalysis) -> np.ndarray:
        seeds = np.zeros(self.index.n_nodes)
        entities = [
            entity_id
            for entity_id in analysis.entities
            if self.index.entity_df[entity_id] > 0
        ]

        if entities:
            weights = self.index.idf[entities]
            nodes = [self.index.entity_node(entity_id) for entity_id in entities]
            seeds[nodes] += self.entity_weight * weights / weights.sum()

        if analysis.sources:
            nodes = [self.index.source_node(source) for source in analysis.sources]
            seeds[nodes] += self.source_weight / len(nodes)

        dates = [self.index.date_node(day) for day in analysis.dates]
        dates = [node for node in dates if node is not None]

        if dates:
            seeds[dates] += self.date_weight / len(dates)

        return seeds

    def score_analyses(self, analyses: list[QueryAnalysis]) -> np.ndarray:
        results = []

        for start in range(0, len(analyses), self.batch_size):
            batch = analyses[start : start + self.batch_size]
            seeds = np.vstack([self.seed_vector(analysis) for analysis in batch])
            scores = self.index.personalized_pagerank(seeds, damping=self.damping)
            results.append(scores[:, : self.index.n_chunks])

        return np.vstack(results)

    def score(self, queries: list[str]) -> np.ndarray:
        return self.score_analyses(self.analyzer.analyze_many(queries))
