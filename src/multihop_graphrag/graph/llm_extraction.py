from dataclasses import dataclass

from multihop_graphrag.chunking import Chunk, chunk_corpus
from multihop_graphrag.data import Article
from multihop_graphrag.llm import LLMClient

WINDOW_TOKENS = 1200
MAX_OUTPUT_TOKENS = 1500

SYSTEM_PROMPT = "You build knowledge graphs from news articles."

EXTRACTION_PROMPT = """Extract named entities and the relations between them.
Answer only with lines in this format:
E|entity name|type
R|source entity|relation|target entity
Types: person, organization, location, product, event, work, other.
Use the most complete name of every entity ("Sam Bankman-Fried", not "he" or \
"Bankman-Fried"). Keep relations to 2-5 words. Skip dates, amounts and generic nouns.

Title: {title}
Text: {text}"""

ENTITY_TYPES = {"person", "organization", "location", "product", "event", "work"}


@dataclass(frozen=True)
class ExtractedEntity:
    name: str
    kind: str


@dataclass(frozen=True)
class ExtractedRelation:
    source: str
    relation: str
    target: str


@dataclass
class WindowExtraction:
    doc_id: int
    position: int
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]
    prompt_tokens: int
    completion_tokens: int


def parse_extraction(
    text: str,
) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
    entities = []
    relations = []

    for line in text.splitlines():
        parts = [part.strip() for part in line.strip().strip("`").split("|")]

        if parts[0] == "E" and len(parts) >= 3 and parts[1]:
            kind = parts[2].lower()
            entities.append(
                ExtractedEntity(parts[1], kind if kind in ENTITY_TYPES else "other")
            )
        elif parts[0] == "R" and len(parts) >= 4 and parts[1] and parts[3]:
            relations.append(ExtractedRelation(parts[1], parts[2], parts[3]))

    known = {entity.name for entity in entities}

    for relation in relations:
        for name in (relation.source, relation.target):
            if name not in known:
                entities.append(ExtractedEntity(name, "other"))
                known.add(name)

    return entities, relations


def extraction_prompts(
    corpus: list[Article],
    window_tokens: int = WINDOW_TOKENS,
) -> list[tuple[Chunk, str]]:
    windows = chunk_corpus(corpus, window_tokens)
    titles = {article.doc_id: article.title for article in corpus}

    return [
        (
            window,
            EXTRACTION_PROMPT.format(title=titles[window.doc_id], text=window.text),
        )
        for window in windows
    ]


def extract_corpus(
    corpus: list[Article],
    client: LLMClient,
    window_tokens: int = WINDOW_TOKENS,
    cached_only: bool = False,
) -> list[WindowExtraction]:
    pairs = extraction_prompts(corpus, window_tokens)

    if cached_only:
        completions = [
            client.cached(prompt, system=SYSTEM_PROMPT, max_tokens=MAX_OUTPUT_TOKENS)
            for _, prompt in pairs
        ]
    else:
        completions = client.complete_many(
            [prompt for _, prompt in pairs],
            system=SYSTEM_PROMPT,
            max_tokens=MAX_OUTPUT_TOKENS,
            desc="llm extraction",
        )

    extractions = []

    for (window, _), completion in zip(pairs, completions, strict=True):
        if completion is None:
            continue

        entities, relations = parse_extraction(completion.text)
        extractions.append(
            WindowExtraction(
                doc_id=window.doc_id,
                position=window.position,
                entities=entities,
                relations=relations,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
            )
        )

    return extractions
