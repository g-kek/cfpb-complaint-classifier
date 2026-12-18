import re
from functools import lru_cache

import tiktoken

from multihop_graphrag.config import TOKENIZER

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z0-9])")
WHITESPACE = re.compile(r"\s+")
NON_ALNUM = re.compile(r"[^a-z0-9]")


@lru_cache(maxsize=1)
def encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(TOKENIZER)


def count_tokens(text: str) -> int:
    if not text:
        return 0

    return len(encoder().encode(text, disallowed_special=()))


def truncate_tokens(text: str, max_tokens: int) -> str:
    ids = encoder().encode(text, disallowed_special=())

    if len(ids) <= max_tokens:
        return text

    return encoder().decode(ids[:max_tokens])


def clean_text(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    sentences = SENTENCE_BOUNDARY.split(clean_text(text))

    return [sentence for sentence in sentences if sentence]


def normalize_for_match(text: str) -> str:
    return NON_ALNUM.sub("", text.lower())
