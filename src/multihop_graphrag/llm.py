import hashlib
import json
import logging
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from openai import (
    APIConnectionError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from tqdm import tqdm

from multihop_graphrag.config import LLMSettings

logger = logging.getLogger(__name__)

RETRIES = 8


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    def __init__(self, settings: LLMSettings, cache_path: Path | None = None):
        self.settings = settings
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout,
            max_retries=2,
        )
        self.cache_path = cache_path
        self.cache = self._load_cache()
        self.lock = threading.Lock()

    def _load_cache(self) -> dict[str, Completion]:
        if self.cache_path is None or not self.cache_path.exists():
            return {}

        cache = {}

        with self.cache_path.open() as file:
            for line in file:
                record = json.loads(line)
                key = record.pop("key")
                cache[key] = Completion(**record)

        return cache

    def _key(self, messages: list[dict], max_tokens: int) -> str:
        payload = json.dumps([self.settings.model, messages, max_tokens])

        return hashlib.sha256(payload.encode()).hexdigest()

    def _remember(self, key: str, completion: Completion) -> None:
        with self.lock:
            self.cache[key] = completion

            if self.cache_path is not None:
                with self.cache_path.open("a") as file:
                    file.write(json.dumps({"key": key, **asdict(completion)}) + "\n")

    def _create(self, messages: list[dict], max_tokens: int):
        for attempt in range(RETRIES):
            try:
                return self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
            except (RateLimitError, APIConnectionError, APITimeoutError):
                if attempt == RETRIES - 1:
                    raise

                time.sleep(min(60, 5 * 2**attempt))

    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict]:
        messages = [{"role": "user", "content": prompt}]

        if system:
            messages.insert(0, {"role": "system", "content": system})

        return messages

    def cached(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 1024,
    ) -> Completion | None:
        return self.cache.get(self._key(self._messages(prompt, system), max_tokens))

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 1024,
    ) -> Completion:
        messages = self._messages(prompt, system)
        key = self._key(messages, max_tokens)

        if key in self.cache:
            return self.cache[key]

        response = self._create(messages, max_tokens)
        completion = Completion(
            text=response.choices[0].message.content or "",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )
        self._remember(key, completion)

        return completion

    def complete_many(
        self,
        prompts: Iterable[str],
        system: str | None = None,
        max_tokens: int = 1024,
        desc: str = "llm",
    ) -> list[Completion | None]:
        prompts = list(prompts)

        def run(prompt: str) -> Completion | None:
            try:
                return self.complete(prompt, system=system, max_tokens=max_tokens)
            except OpenAIError as error:
                logger.warning("llm request failed: %s", error)
                return None

        with ThreadPoolExecutor(max_workers=self.settings.workers) as pool:
            return list(tqdm(pool.map(run, prompts), total=len(prompts), desc=desc))
