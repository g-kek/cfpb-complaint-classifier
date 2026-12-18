import argparse
import json
import random

import numpy as np
import pandas as pd

from multihop_graphrag.config import (
    ARTIFACTS_DIR,
    RESULTS_DIR,
    SPLIT_SEED,
    LLMSettings,
    ensure_dirs,
)
from multihop_graphrag.data import Dataset, download_dataset
from multihop_graphrag.evaluation.experiments import GRAPH_WEIGHTS, run_experiments
from multihop_graphrag.evaluation.plots import make_figures
from multihop_graphrag.graph.llm_extraction import extract_corpus, extraction_prompts
from multihop_graphrag.llm import LLMClient
from multihop_graphrag.retrieval.gate import NullGate, gate_features
from multihop_graphrag.retrieval.pipeline import PipelineConfig
from multihop_graphrag.workbench import Workbench, llm_extractions

LLM_CACHE = ARTIFACTS_DIR / "llm_cache.jsonl"


def command_download(args: argparse.Namespace) -> None:
    download_dataset()


def command_extract_llm(args: argparse.Namespace) -> None:
    dataset = Dataset.load()
    client = LLMClient(LLMSettings.from_env(), LLM_CACHE)
    articles = random.Random(SPLIT_SEED).sample(dataset.corpus, len(dataset.corpus))
    extract_corpus(articles, client, cached_only=args.cached_only)


def command_graph_stats(args: argparse.Namespace) -> None:
    dataset = Dataset.load()
    bench = Workbench.create(dataset, dense_model=None, sentences=False)
    extractions = llm_extractions(dataset)
    windows = len(extraction_prompts(dataset.corpus))
    prompt = sum(item.prompt_tokens for item in extractions)
    completion = sum(item.completion_tokens for item in extractions)
    share = len(extractions) / windows

    stats = {
        "ner_graph": {
            **bench.graph.stats,
            "chunks": len(bench.collection.chunks),
            "articles": len(dataset.corpus),
            "sources": len(bench.index.sources),
            "dates": len(bench.index.dates),
            "nodes": bench.index.n_nodes,
            "edges": int(bench.index.transition.nnz // 2),
        },
        "llm_extraction": {
            "windows_done": len(extractions),
            "windows_total": windows,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "entities": sum(len(item.entities) for item in extractions),
            "relations": sum(len(item.relations) for item in extractions),
            "projected_total_tokens": int((prompt + completion) / max(share, 1e-9)),
        },
    }
    (RESULTS_DIR / "graph_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def command_evaluate(args: argparse.Namespace) -> None:
    bench = Workbench.create()
    summary = run_experiments(bench)
    make_figures(summary, bench.graph, bench.dataset.corpus)
    columns = ["method", "k", "recall", "hit", "full", "mrr", "evidence", "tokens"]
    print(summary[summary["k"].isin([4, 10])][columns].round(3).to_string(index=False))


def command_ask(args: argparse.Namespace) -> None:
    bench = Workbench.create()
    dev = bench.dataset.split["dev"]
    dev_features = bench.retriever.features([query.text for query in dev])
    gate = NullGate.fit(
        gate_features(dev_features, bench.analyzer),
        np.array([query.is_null for query in dev]),
    )

    for question in args.questions:
        features = bench.retriever.features([question])
        analysis = features.analyses[0]
        names = [bench.graph.entities.names[entity] for entity in analysis.entities]
        probability = gate.probabilities(gate_features(features, bench.analyzer))[0]

        print(f"\nQ: {question}")
        print(f"  sources: {analysis.sources}  dates: {analysis.dates}")
        print(f"  entities: {names}  unknown: {analysis.unknown_entities}")
        print(f"  null probability: {probability:.2f} (threshold {gate.threshold:.2f})")

        if probability > gate.threshold:
            print("  early exit -> Insufficient information. (0 tokens)")
            continue

        config = PipelineConfig(
            "ask", per_doc=1, sentences=args.sentences, **GRAPH_WEIGHTS
        )
        run = bench.retriever.run(config, features)
        chunk_ids = run.rankings[0][: args.k]
        texts = run.texts[0] if run.texts else None
        prompt = bench.retriever_prompt(question, chunk_ids, texts)

        print(f"  prompt tokens: {prompt.tokens}")
        print(prompt.context)

        if args.answer:
            client = LLMClient(LLMSettings.from_env(), LLM_CACHE)
            completion = client.complete(prompt.text, max_tokens=64)
            answer = completion.text.strip()
            print(f"  answer: {answer}  ({completion.total_tokens} tokens)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mhrag")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download").set_defaults(handler=command_download)

    extract = commands.add_parser("extract-llm")
    extract.add_argument("--cached-only", action="store_true")
    extract.set_defaults(handler=command_extract_llm)

    commands.add_parser("graph-stats").set_defaults(handler=command_graph_stats)
    commands.add_parser("evaluate").set_defaults(handler=command_evaluate)

    ask = commands.add_parser("ask")
    ask.add_argument("questions", nargs="+")
    ask.add_argument("--k", type=int, default=4)
    ask.add_argument("--sentences", type=int, default=2)
    ask.add_argument("--answer", action="store_true")
    ask.set_defaults(handler=command_ask)

    return parser


def main() -> None:
    ensure_dirs()
    pd.set_option("display.width", 200)
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
