from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from multihop_graphrag.config import FIGURES_DIR
from multihop_graphrag.graph.builder import KnowledgeGraph

HIGHLIGHT = {
    "BM25": "#8c8c8c",
    "Dense bge-base": "#b07aa1",
    "Hybrid BM25+dense": "#76b7b2",
    "Hybrid + doc dedup": "#59a14f",
    "Graph PPR only": "#edc948",
    "GraphRAG hybrid": "#4e79a7",
    "GraphRAG + 1 sent/doc": "#f28e2b",
    "GraphRAG + 2 sent/doc": "#e15759",
    "GraphRAG + 4 sent/doc": "#9c755f",
    "GraphRAG + 2 sent/doc + null gate": "#d62728",
}


def pareto_front(points: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    ordered = points.sort_values([x, y], ascending=[True, False])
    front = []
    best = -1.0

    for _, row in ordered.iterrows():
        if row[y] > best:
            front.append(row)
            best = row[y]

    return pd.DataFrame(front)


def plot_pareto(summary: pd.DataFrame, metric: str, path: Path, title: str) -> None:
    points = summary[summary["method"].isin(HIGHLIGHT)]
    figure, axis = plt.subplots(figsize=(10, 6.5))

    for method, color in HIGHLIGHT.items():
        group = points[points["method"] == method].sort_values("tokens")
        axis.plot(
            group["tokens"],
            group[metric],
            "o-",
            color=color,
            label=method,
            markersize=4,
            linewidth=1.6,
        )

    front = pareto_front(points, "tokens", metric)
    axis.plot(
        front["tokens"],
        front[metric],
        "--",
        color="black",
        linewidth=1,
        label="Pareto front",
    )
    axis.set_xscale("log")
    axis.set_xlabel("Средний расход токенов на запрос (промпт генератора, log)")
    axis.set_ylabel(metric)
    axis.set_title(title)
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=8, loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_subgraph(
    graph: KnowledgeGraph, articles, entity_name: str, path: Path
) -> None:
    entities = graph.entity_frame()
    entity_id = int(entities.loc[entities["name"] == entity_name, "entity_id"].iloc[0])
    relations = graph.relations
    linked = relations[
        (relations["head"] == entity_id) | (relations["tail"] == entity_id)
    ]
    linked = linked.sort_values("weight", ascending=False).head(18)
    network = nx.Graph()

    for head, tail, weight in zip(
        linked["head"], linked["tail"], linked["weight"], strict=True
    ):
        network.add_edge(
            graph.entities.names[head], graph.entities.names[tail], weight=weight
        )

    mentions = graph.mentions[graph.mentions["entity_id"] == entity_id]
    docs = mentions["doc_id"].value_counts().head(6).index

    for doc_id in docs:
        article = articles[doc_id]
        title = f"doc: {article.title[:28]}…"
        network.add_edge(graph.entities.names[entity_id], title, weight=1)
        network.add_edge(title, f"src: {article.source}", weight=1)
        network.add_edge(title, f"date: {article.published}", weight=1)

    colors = [
        "#e15759"
        if node.startswith("doc:")
        else "#59a14f"
        if node.startswith("src:")
        else "#edc948"
        if node.startswith("date:")
        else "#4e79a7"
        for node in network.nodes
    ]
    figure, axis = plt.subplots(figsize=(13, 9))
    layout = nx.spring_layout(network, seed=7, k=0.9)
    nx.draw_networkx(
        network,
        layout,
        ax=axis,
        node_color=colors,
        node_size=420,
        font_size=7,
        edge_color="#bbbbbb",
    )
    axis.set_title(
        f"Фрагмент графа вокруг «{entity_name}»: Entity / Article / Source / Date"
    )
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def make_figures(summary: pd.DataFrame, graph: KnowledgeGraph, articles) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_pareto(
        summary,
        "recall",
        FIGURES_DIR / "pareto_recall.png",
        "Doc Recall@k vs токены (test, k=1..20)",
    )
    plot_pareto(
        summary,
        "evidence",
        FIGURES_DIR / "pareto_evidence.png",
        "Evidence recall vs токены (test, k=1..20)",
    )
    plot_subgraph(graph, articles, "Bankman-Fried", FIGURES_DIR / "graph_sbf.png")
