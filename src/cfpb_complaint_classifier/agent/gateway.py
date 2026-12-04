import asyncio
import json
import time
from collections import deque
from typing import Any

import httpx

from cfpb_complaint_classifier.core.config import Settings


class AgentError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class Gateway:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.semaphore = asyncio.Semaphore(2)
        self.calls: deque[float] = deque()
        self.tokens: deque[list[float | int]] = deque()

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        key = self.settings.agent_api_key.get_secret_value()
        if not key:
            raise AgentError(503, "Укажите AGENT_API_KEY в .env и перезапустите API.")
        async with self.semaphore:
            now = time.monotonic()
            while self.calls and now - self.calls[0] >= 60:
                self.calls.popleft()
            while self.tokens and now - self.tokens[0][0] >= 60:
                self.tokens.popleft()
            if len(self.calls) >= 20:
                raise AgentError(429, "Лимит 20 запросов к модели в минуту. Подождите.")
            text_messages = []
            image_budget = 0
            for message in messages:
                content = message.get("content")
                if isinstance(content, list):
                    content = [part for part in content if part.get("type") == "text"]
                    image_budget += 16384
                text_messages.append({**message, "content": content})
            estimate = (
                len(json.dumps([text_messages, tools], ensure_ascii=False).encode())
                + image_budget
                + 2000
            )
            if sum(item[1] for item in self.tokens) + estimate > 100000:
                raise AgentError(429, "Исчерпан минутный бюджет токенов. Подождите.")
            reservation: list[float | int] = [now, estimate]
            self.tokens.append(reservation)
            self.calls.append(now)
            payload: dict[str, Any] = {
                "model": self.settings.agent_model,
                "messages": messages,
                "max_tokens": 2000,
                "temperature": 0.1,
                "tools": tools,
                "tool_choice": "auto" if tools else "none",
            }
            if not tools:
                payload.pop("tools")
                payload.pop("tool_choice")
            try:
                response = await self.client.post(
                    f"{self.settings.agent_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
                    timeout=httpx.Timeout(
                        self.settings.agent_timeout_seconds, connect=5
                    ),
                )
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                if not isinstance(message, dict):
                    raise ValueError("Invalid model response")
                usage = (data.get("usage") or {}).get("total_tokens")
                if isinstance(usage, int) and usage > 0:
                    reservation[1] = usage
                return message
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    raise AgentError(
                        429, "Шлюз ограничил запросы. Подождите минуту."
                    ) from None
                raise AgentError(502, "Шлюз модели вернул ошибку.") from None
            except httpx.TimeoutException:
                raise AgentError(
                    504, "Модель не ответила вовремя. Повторите запрос."
                ) from None
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
            ):
                raise AgentError(502, "Не удалось получить ответ от модели.") from None
