import numpy as np
from scipy import sparse

from multihop_graphrag.chunking import Collection
from multihop_graphrag.graph.builder import KnowledgeGraph


class GraphIndex:
    def __init__(
        self,
        graph: KnowledgeGraph,
        collection: Collection,
        relation_weight: float = 1.0,
        doc_weight: float = 1.0,
    ):
        self.graph = graph
        self.collection = collection
        articles = collection.articles
        self.sources = sorted({article.source for article in articles})
        self.dates = sorted({article.published for article in articles})
        self.source_index = {source: index for index, source in enumerate(self.sources)}
        self.date_index = {day: index for index, day in enumerate(self.dates)}

        self.n_chunks = len(collection.chunks)
        self.n_entities = len(graph.entities)
        self.n_docs = len(articles)
        self.entity_offset = self.n_chunks
        self.doc_offset = self.entity_offset + self.n_entities
        self.source_offset = self.doc_offset + self.n_docs
        self.date_offset = self.source_offset + len(self.sources)
        self.n_nodes = self.date_offset + len(self.dates)

        self.chunk_entity = self._chunk_entity_matrix()
        document_frequency = np.asarray((self.chunk_entity > 0).sum(axis=0)).ravel()
        self.entity_df = document_frequency
        self.idf = np.log((self.n_chunks + 1) / (document_frequency + 1))
        self.transition = self._transition(relation_weight, doc_weight)

    def _chunk_entity_matrix(self) -> sparse.csr_matrix:
        chunk_of_sentence = {}

        for chunk in self.collection.chunks:
            for sentence in chunk.sentence_ids:
                chunk_of_sentence[(chunk.doc_id, sentence)] = chunk.chunk_id

        mentions = self.graph.mentions
        rows = [
            chunk_of_sentence.get((doc_id, sentence), -1)
            for doc_id, sentence in zip(
                mentions["doc_id"], mentions["sentence"], strict=True
            )
        ]
        rows = np.array(rows)
        mask = rows >= 0
        matrix = sparse.coo_matrix(
            (np.ones(mask.sum()), (rows[mask], mentions["entity_id"].to_numpy()[mask])),
            shape=(self.n_chunks, self.n_entities),
        )

        return matrix.tocsr()

    def _relation_matrix(self) -> sparse.csr_matrix:
        relations = self.graph.relations
        matrix = sparse.coo_matrix(
            (
                np.log1p(relations["weight"].to_numpy(dtype=float)),
                (relations["head"].to_numpy(), relations["tail"].to_numpy()),
            ),
            shape=(self.n_entities, self.n_entities),
        ).tocsr()

        return matrix + matrix.T

    def _metadata_blocks(self) -> tuple[sparse.csr_matrix, ...]:
        chunk_doc = sparse.coo_matrix(
            (
                np.ones(self.n_chunks),
                (np.arange(self.n_chunks), self.collection.doc_of_chunk),
            ),
            shape=(self.n_chunks, self.n_docs),
        ).tocsr()
        doc_ids = np.arange(self.n_docs)
        articles = self.collection.articles
        doc_source = sparse.coo_matrix(
            (
                np.ones(self.n_docs),
                (doc_ids, [self.source_index[article.source] for article in articles]),
            ),
            shape=(self.n_docs, len(self.sources)),
        ).tocsr()
        doc_date = sparse.coo_matrix(
            (
                np.ones(self.n_docs),
                (doc_ids, [self.date_index[article.published] for article in articles]),
            ),
            shape=(self.n_docs, len(self.dates)),
        ).tocsr()

        return chunk_doc, doc_source, doc_date

    def _transition(
        self, relation_weight: float, doc_weight: float
    ) -> sparse.csr_matrix:
        chunk_doc, doc_source, doc_date = self._metadata_blocks()
        blocks = [[None] * 5 for _ in range(5)]
        blocks[0][1] = self.chunk_entity
        blocks[1][0] = self.chunk_entity.T
        blocks[1][1] = relation_weight * self._relation_matrix()
        blocks[0][2] = doc_weight * chunk_doc
        blocks[2][0] = doc_weight * chunk_doc.T
        blocks[2][3] = doc_source
        blocks[3][2] = doc_source.T
        blocks[2][4] = doc_date
        blocks[4][2] = doc_date.T
        sizes = [
            self.n_chunks,
            self.n_entities,
            self.n_docs,
            len(self.sources),
            len(self.dates),
        ]

        for index, size in enumerate(sizes):
            if blocks[index][index] is None:
                blocks[index][index] = sparse.csr_matrix((size, size))

        adjacency = sparse.bmat(blocks, format="csr")
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        inverse = sparse.diags(
            np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
        )

        return (inverse @ adjacency).tocsr()

    def entity_node(self, entity_id: int) -> int:
        return self.entity_offset + entity_id

    def source_node(self, source: str) -> int:
        return self.source_offset + self.source_index[source]

    def date_node(self, day) -> int | None:
        index = self.date_index.get(day)

        return None if index is None else self.date_offset + index

    def personalized_pagerank(
        self,
        seeds: np.ndarray,
        damping: float = 0.5,
        iterations: int = 30,
    ) -> np.ndarray:
        totals = seeds.sum(axis=1, keepdims=True)
        restart = np.divide(seeds, totals, out=np.zeros_like(seeds), where=totals > 0)
        scores = restart.copy()
        transposed = self.transition.T.tocsr()

        for _ in range(iterations):
            scores = (1 - damping) * restart + damping * (transposed @ scores.T).T

        return scores
