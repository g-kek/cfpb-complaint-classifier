import re
from collections import defaultdict
from dataclasses import dataclass

WORD = re.compile(r"[A-Za-z0-9]+")
POSSESSIVE = re.compile(r"['’]s\b", re.IGNORECASE)
LEADING_ARTICLE = re.compile(r"^(the|a|an)\s+", re.IGNORECASE)

MAX_NGRAM = 6


def raw_words(text: str) -> list[str]:
    return WORD.findall(POSSESSIVE.sub("", text))


def entity_key(name: str) -> str:
    return " ".join(raw_words(LEADING_ARTICLE.sub("", name.strip()))).lower()


def is_valid_key(key: str) -> bool:
    return len(key) > 1 and not key.replace(" ", "").isdigit()


@dataclass
class EntityTable:
    keys: list[str]
    names: list[str]
    kinds: list[str]
    aliases: dict[str, int]

    def __len__(self) -> int:
        return len(self.keys)

    def lookup(self, key: str) -> int | None:
        return self.aliases.get(key)


def merge_surface_forms(
    surface_counts: dict[str, dict[str, int]],
    kinds: dict[str, dict[str, int]],
) -> EntityTable:
    groups = defaultdict(list)

    for key in surface_counts:
        groups[key.replace(" ", "")].append(key)

    keys, names, entity_kinds = [], [], []
    aliases = {}

    for variants in groups.values():
        variants.sort(key=lambda key: -sum(surface_counts[key].values()))
        forms = defaultdict(int)
        kind_votes = defaultdict(int)

        for key in variants:
            for form, count in surface_counts[key].items():
                forms[form] += count

            for kind, count in kinds[key].items():
                kind_votes[kind] += count

        entity_id = len(keys)
        keys.append(variants[0])
        names.append(max(forms, key=forms.get))
        entity_kinds.append(max(kind_votes, key=kind_votes.get))

        for key in variants:
            aliases[key] = entity_id

    return EntityTable(keys=keys, names=names, kinds=entity_kinds, aliases=aliases)


class Gazetteer:
    def __init__(self, aliases: dict[str, int], max_ngram: int = MAX_NGRAM):
        self.aliases = aliases
        self.max_ngram = max_ngram

    def find(self, text: str) -> list[tuple[int, int, int]]:
        tokens = raw_words(text)
        lowered = [token.lower() for token in tokens]
        matches = []
        position = 0

        while position < len(tokens):
            longest = min(self.max_ngram, len(tokens) - position)

            for size in range(longest, 0, -1):
                if size == 1 and not tokens[position][0].isupper():
                    continue

                entity_id = self.aliases.get(
                    " ".join(lowered[position : position + size])
                )

                if entity_id is not None:
                    matches.append((entity_id, position, position + size))
                    position += size
                    break
            else:
                position += 1

        return matches
