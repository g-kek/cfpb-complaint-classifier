import json
import re
from importlib.resources import files

from cfpb_complaint_classifier.agent.schemas import RunbookExcerpt

RUNBOOK = json.loads(
    files("cfpb_complaint_classifier.agent")
    .joinpath("runbook.json")
    .read_text(encoding="utf-8")
)


def retrieve(question: str, limit: int = 2) -> list[RunbookExcerpt]:
    tokens = set(re.findall(r"[^\W_]+", question.casefold()))
    ranked = []

    for section in RUNBOOK:
        score = sum(
            any(token.startswith(stem) for token in tokens)
            for stem in section["keywords"]
        )

        if score:
            ranked.append((score, section))

    ranked.sort(key=lambda hit: hit[0], reverse=True)

    return [
        RunbookExcerpt(
            id=section["id"],
            title=section["title"],
            text="\n".join(section["paragraphs"]),
        )
        for _, section in ranked[:limit]
    ]
