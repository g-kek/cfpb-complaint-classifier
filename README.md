# GraphRAG на MultiHopRAG

Граф знаний по 609 статьям [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) и гибридный поиск «граф + BM25 + векторы». Цель — максимальный Recall@k при минимальном расходе токенов на запрос. Подробности в [docs/report.md](docs/report.md) ([PDF](docs/report.pdf)).

## Итог (test, 1789 вопросов, при k = 4 / 10 документах)

| Метод | Recall@4 | Recall@10 | MRR | Токенов@10 |
|---|---|---|---|---|
| BM25 (бейзлайн) | 0.583 | 0.761 | 0.839 | 2614 |
| Dense bge-base (векторный RAG) | 0.484 | 0.649 | 0.773 | 2504 |
| Hybrid BM25 + dense | 0.586 | 0.759 | 0.845 | 2602 |
| Graph PPR only (HippoRAG-style) | 0.350 | 0.483 | 0.491 | 2634 |
| **GraphRAG hybrid** | **0.777** | **0.917** | **0.899** | 2749 |
| **GraphRAG + 1 предложение/док** | **0.777** | **0.917** | **0.899** | **786** |
| GraphRAG + 2 предл./док + null gate | 0.769 | 0.908 | 0.890 | 1007 |

- +19 п.п. Recall@4 и +16 п.п. Recall@10 к лучшему бейзлайну.
- В 3.3 раза меньше токенов, чем у BM25@10, при Recall выше на 0.16.
- Null-gate без LLM отсекает 92.9% null-вопросов (0 токенов) при 0.95% ложных отказов.
- Индексация графа: **0 LLM-токенов** (spaCy NER, ~1 мин на CPU). LLM-экстракция того же корпуса по замеру стоит ~2.1M токенов.

![pareto](docs/figures/pareto_recall.png)

## Граф

| Узлы | Кол-во | Рёбра |
|---|---|---|
| Chunk (256 ток.) | 6 109 | Chunk–Entity (упоминание) |
| Entity | 19 369 | Entity–Entity (со-встречаемость в предложении, 52 450) |
| Article | 609 | Chunk–Article |
| Source | 49 | Article–Source |
| Date | 61 | Article–Date |

Всего 26 197 узлов и 111 619 рёбер. Хранение: parquet-таблицы `entities / aliases / mentions / relations` + `stats.json` (`artifacts/graph_ner/`).

![graph](docs/figures/graph_sbf.png)

## Запуск

```bash
uv sync
uv run mhrag download
uv run mhrag graph-stats
uv run mhrag evaluate
uv run mhrag ask "Which company, covered by Engadget and Polygon, is set to release an updated gaming hardware with over 300 improvements on November 16?" --answer
```

Для `--answer` и `extract-llm` заполните `.env` по образцу `.env.example`.

## Структура

```
src/multihop_graphrag/
  data.py, chunking.py, text.py, llm.py, config.py, workbench.py, cli.py
  graph/       ner.py, llm_extraction.py, entities.py, builder.py, index.py
  retrieval/   lexical.py, dense.py, fusion.py, query.py, graph.py,
               pipeline.py, compression.py, gate.py, context.py, rerank.py
  evaluation/  runner.py, experiments.py, plots.py
results/       summary.csv, by_type.csv, gate.json, graph_stats.json
docs/          report.md, figures/
```
