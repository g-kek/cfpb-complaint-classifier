import random
from dataclasses import dataclass

from multihop_graphrag.chunking import Collection
from multihop_graphrag.config import ARTIFACTS_DIR, DENSE_MODEL, SPLIT_SEED, LLMSettings
from multihop_graphrag.data import Dataset
from multihop_graphrag.graph.builder import (
    KnowledgeGraph,
    build_llm_graph,
    build_ner_graph,
)
from multihop_graphrag.graph.index import GraphIndex
from multihop_graphrag.graph.llm_extraction import extract_corpus
from multihop_graphrag.graph.ner import load_or_extract_mentions
from multihop_graphrag.llm import LLMClient
from multihop_graphrag.retrieval.compression import SentenceSelector
from multihop_graphrag.retrieval.context import ContextBuilder
from multihop_graphrag.retrieval.dense import DenseScorer, model_slug
from multihop_graphrag.retrieval.lexical import BM25Scorer
from multihop_graphrag.retrieval.pipeline import HybridRetriever
from multihop_graphrag.retrieval.query import QueryAnalyzer

LLM_CACHE = ARTIFACTS_DIR / "llm_cache.jsonl"


@dataclass
class Prompt:
    text: str
    context: str
    tokens: int


def graph_dir(name: str):
    return ARTIFACTS_DIR / f"graph_{name}"


def llm_extractions(
    dataset: Dataset, client: LLMClient | None = None, cached_only=True
):
    articles = random.Random(SPLIT_SEED).sample(dataset.corpus, len(dataset.corpus))
    client = client or LLMClient(LLMSettings.from_env(), LLM_CACHE)

    return extract_corpus(articles, client, cached_only=cached_only)


def build_graph(dataset: Dataset, name: str) -> KnowledgeGraph:
    if name == "ner":
        mentions = load_or_extract_mentions(
            dataset.corpus, ARTIFACTS_DIR / "ner_mentions.parquet"
        )
        graph = build_ner_graph(mentions)
    else:
        graph = build_llm_graph(llm_extractions(dataset), dataset.corpus)

    graph.save(graph_dir(name))

    return graph


def load_graph(
    dataset: Dataset, name: str = "ner", rebuild: bool = False
) -> KnowledgeGraph:
    directory = graph_dir(name)

    if rebuild or not (directory / "stats.json").exists():
        return build_graph(dataset, name)

    return KnowledgeGraph.load(directory, name)


@dataclass
class Workbench:
    dataset: Dataset
    collection: Collection
    graph: KnowledgeGraph
    index: GraphIndex
    analyzer: QueryAnalyzer
    retriever: HybridRetriever
    dense: DenseScorer | None

    @classmethod
    def create(
        cls,
        dataset: Dataset | None = None,
        chunk_tokens: int = 256,
        graph_name: str = "ner",
        dense_model: str | None = DENSE_MODEL,
        sentences: bool = True,
    ) -> "Workbench":
        dataset = dataset or Dataset.load()
        collection = Collection(dataset.corpus, chunk_tokens)
        texts = collection.indexed_texts()
        graph = load_graph(dataset, graph_name)
        index = GraphIndex(graph, collection)
        analyzer = QueryAnalyzer(dataset.corpus, graph)
        dense = None

        if dense_model:
            slug = model_slug(dense_model)
            dense = DenseScorer(
                texts, dense_model, ARTIFACTS_DIR / f"emb_{slug}_{collection.name}.npy"
            )

        selector = None

        if sentences:
            cache = None

            if dense is not None:
                cache = ARTIFACTS_DIR / f"emb_{slug}_sentences{chunk_tokens}.npy"

            selector = SentenceSelector(collection, dense, cache)

        retriever = HybridRetriever(
            collection,
            BM25Scorer(texts),
            index,
            analyzer,
            dense=dense,
            selector=selector,
        )

        return cls(dataset, collection, graph, index, analyzer, retriever, dense)

    def retriever_prompt(
        self, question: str, chunk_ids: list[int], texts=None
    ) -> Prompt:
        builder = ContextBuilder(self.collection)

        return Prompt(
            text=builder.prompt(question, chunk_ids, texts),
            context=builder.render(chunk_ids, texts),
            tokens=builder.prompt_tokens(question, chunk_ids, texts),
        )
