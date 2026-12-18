import re
from dataclasses import dataclass, field
from datetime import date

from multihop_graphrag.data import Article
from multihop_graphrag.graph.builder import KnowledgeGraph
from multihop_graphrag.graph.entities import Gazetteer, entity_key
from multihop_graphrag.graph.ner import ENTITY_LABELS, load_nlp

MONTHS = {
    name: number
    for number, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
MONTH_FIRST = re.compile(
    rf"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})",
    re.IGNORECASE,
)
DAY_FIRST = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_PATTERN})\.?,?\s+(\d{{4}})",
    re.IGNORECASE,
)
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
SOURCE_SPLIT = re.compile(r"\s+[-|]\s+|:\s+")


@dataclass
class QueryAnalysis:
    text: str
    sources: list[str] = field(default_factory=list)
    source_spans: list[tuple[int, int, frozenset[str]]] = field(default_factory=list)
    dates: list[date] = field(default_factory=list)
    entities: list[int] = field(default_factory=list)
    unknown_entities: list[str] = field(default_factory=list)


def source_aliases(source: str) -> set[str]:
    base = SOURCE_SPLIT.split(source)[0].strip()
    aliases = {source, base}

    for alias in list(aliases):
        if alias.lower().startswith("the "):
            aliases.add(alias[4:])

    return {alias for alias in aliases if alias}


def parse_dates(text: str) -> list[date]:
    found = []

    for match in MONTH_FIRST.finditer(text):
        month, day, year = match.groups()
        found.append((int(year), MONTHS[month.lower()], int(day)))

    for match in DAY_FIRST.finditer(text):
        day, month, year = match.groups()
        found.append((int(year), MONTHS[month.lower()], int(day)))

    for match in ISO_DATE.finditer(text):
        found.append(tuple(int(part) for part in match.groups()))

    dates = []

    for year, month, day in found:
        try:
            value = date(year, month, day)
        except ValueError:
            continue

        if value not in dates:
            dates.append(value)

    return dates


class QueryAnalyzer:
    def __init__(self, articles: list[Article], graph: KnowledgeGraph):
        self.graph = graph
        self.alias_sources = {}

        for source in sorted({article.source for article in articles}):
            for alias in source_aliases(source):
                self.alias_sources.setdefault(alias.lower(), set()).add(source)

        self.source_patterns = [
            (
                re.compile(rf"(?<![\w-]){re.escape(alias)}(?![\w-])", re.IGNORECASE),
                frozenset(sources),
                " " not in alias,
            )
            for alias, sources in sorted(
                self.alias_sources.items(), key=lambda item: -len(item[0])
            )
        ]
        self.source_keys = {entity_key(alias) for alias in self.alias_sources}
        self.gazetteer = Gazetteer(graph.entities.aliases)
        self.nlp = load_nlp()

    def find_sources(self, text: str) -> list[tuple[int, int, frozenset[str]]]:
        spans = []

        for pattern, sources, single_word in self.source_patterns:
            for match in pattern.finditer(text):
                if single_word and not match.group(0)[0].isupper():
                    continue

                start, end = match.span()

                if any(
                    start < other_end and other_start < end
                    for other_start, other_end, _ in spans
                ):
                    continue

                spans.append((start, end, sources))

        return sorted(spans)

    def find_entities(self, text: str) -> list[int]:
        entities = []

        for entity_id, _, _ in self.gazetteer.find(text):
            if self.graph.entities.keys[entity_id] in self.source_keys:
                continue

            if entity_id not in entities:
                entities.append(entity_id)

        return entities

    def find_unknown(self, text: str) -> list[str]:
        unknown = []

        for entity in self.nlp(text).ents:
            if entity.label_ not in ENTITY_LABELS:
                continue

            key = entity_key(entity.text)

            if key in self.graph.entities.aliases or key in self.source_keys:
                continue

            unknown.append(entity.text)

        return unknown

    def analyze(self, text: str) -> QueryAnalysis:
        spans = self.find_sources(text)
        sources = []
        masked = list(text)

        for start, end, group in spans:
            masked[start:end] = " " * (end - start)

            for source in sorted(group):
                if source not in sources:
                    sources.append(source)

        masked = "".join(masked)

        return QueryAnalysis(
            text=text,
            sources=sources,
            source_spans=spans,
            dates=parse_dates(text),
            entities=self.find_entities(masked),
            unknown_entities=self.find_unknown(masked),
        )

    def analyze_many(self, texts: list[str]) -> list[QueryAnalysis]:
        return [self.analyze(text) for text in texts]
