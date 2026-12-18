import json

import numpy as np
import pandas as pd

from multihop_graphrag.config import RESULTS_DIR
from multihop_graphrag.evaluation.runner import (
    Evaluator,
    RetrievalRun,
    summarize,
    summarize_by_type,
)
from multihop_graphrag.retrieval.fusion import top_k
from multihop_graphrag.retrieval.gate import NullGate, gate_features
from multihop_graphrag.retrieval.graph import GraphScorer
from multihop_graphrag.retrieval.pipeline import PipelineConfig
from multihop_graphrag.workbench import Workbench

GRAPH_WEIGHTS = {"dense": 0.4, "source": 0.6, "date": 0.2, "entity": 0.0}


def experiment_configs() -> list[PipelineConfig]:
    graph = PipelineConfig("GraphRAG hybrid", per_doc=1, **GRAPH_WEIGHTS)

    return [
        PipelineConfig("BM25", family="baseline"),
        PipelineConfig("Dense bge-base", family="baseline", lexical=0.0, dense=1.0),
        PipelineConfig("Hybrid BM25+dense", family="baseline", dense=0.4),
        PipelineConfig("Hybrid + doc dedup", family="baseline", dense=0.4, per_doc=1),
        graph,
        PipelineConfig(
            "GraphRAG − source",
            per_doc=1,
            family="ablation",
            **{**GRAPH_WEIGHTS, "source": 0.0},
        ),
        PipelineConfig(
            "GraphRAG − date",
            per_doc=1,
            family="ablation",
            **{**GRAPH_WEIGHTS, "date": 0.0},
        ),
        PipelineConfig(
            "GraphRAG + 1 sent/doc", per_doc=1, sentences=1, **GRAPH_WEIGHTS
        ),
        PipelineConfig(
            "GraphRAG + 2 sent/doc", per_doc=1, sentences=2, **GRAPH_WEIGHTS
        ),
        PipelineConfig(
            "GraphRAG + 4 sent/doc", per_doc=1, sentences=4, **GRAPH_WEIGHTS
        ),
        PipelineConfig(
            "GraphRAG + 2 sent/doc + null gate",
            per_doc=1,
            sentences=2,
            gate=True,
            **GRAPH_WEIGHTS,
        ),
        PipelineConfig("GraphRAG + null gate", per_doc=1, gate=True, **GRAPH_WEIGHTS),
    ]


def ppr_run(bench: Workbench, analyses) -> RetrievalRun:
    scorer = GraphScorer(
        bench.index, bench.analyzer, source_weight=2.0, date_weight=2.0
    )
    scores = scorer.score_analyses(analyses)

    return RetrievalRun("Graph PPR only", top_k(scores, 20).tolist(), family="graphrag")


def run_experiments(bench: Workbench) -> pd.DataFrame:
    dev = bench.dataset.split["dev"]
    test = bench.dataset.split["test"]
    retriever = bench.retriever

    dev_features = retriever.features([query.text for query in dev])
    gate = NullGate.fit(
        gate_features(dev_features, bench.analyzer),
        np.array([query.is_null for query in dev]),
    )

    features = retriever.features([query.text for query in test])
    abstained = gate.predict(gate_features(features, bench.analyzer))
    is_null = np.array([query.is_null for query in test])

    evaluator = Evaluator(bench.collection)
    frames = [evaluator.evaluate(ppr_run(bench, features.analyses), test)]

    for config in experiment_configs():
        frames.append(
            evaluator.evaluate(retriever.run(config, features, abstained), test)
        )

    frame = pd.concat(frames, ignore_index=True)
    summary = summarize(frame)
    summary.round(4).to_csv(RESULTS_DIR / "summary.csv", index=False)
    summarize_by_type(frame).round(4).to_csv(RESULTS_DIR / "by_type.csv", index=False)

    gate_report = {
        "threshold": gate.threshold,
        "null_recall": float(abstained[is_null].mean()),
        "false_abstain": float(abstained[~is_null].mean()),
        "test_null_queries": int(is_null.sum()),
        "test_answerable_queries": int((~is_null).sum()),
    }
    (RESULTS_DIR / "gate.json").write_text(json.dumps(gate_report, indent=2))

    return summary
