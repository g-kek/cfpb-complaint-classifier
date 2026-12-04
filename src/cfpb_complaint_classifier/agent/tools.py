import json
import logging
import re
import time
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote, unquote, urlsplit
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
import psutil
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cfpb_complaint_classifier.core.logging import task_context
from cfpb_complaint_classifier.db.tasks import get_result
from cfpb_complaint_classifier.messaging import (
    BrokerUnavailableError,
    QueueOverloadedError,
    publish_task,
)
from cfpb_complaint_classifier.schemas import TaskMessage, TaskRequest
from cfpb_complaint_classifier.services.health import build_health_report

logger = logging.getLogger(__name__)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LogArguments(Arguments):
    service: Literal["all", "api", "worker", "source"] = "all"
    level: Literal["all", "WARNING", "ERROR"] = "all"
    minutes: int = Field(default=15, ge=1, le=60)
    limit: int = Field(default=10, ge=1, le=20)


class SubmitArguments(Arguments):
    text: str = Field(min_length=1, max_length=20000)


class ResultArguments(Arguments):
    task_id: UUID


TOOL_TYPES = {
    "system_health": (Arguments, "Проверить PostgreSQL и память процесса API."),
    "queue_status": (Arguments, "Прочитать очередь RabbitMQ, backlog и consumers."),
    "pipeline_metrics": (
        Arguments,
        "Прочитать скорость обработки, ошибки, RAM worker и p95 из Prometheus.",
    ),
    "recent_logs": (LogArguments, "Прочитать свежие логи из Loki за 1–60 минут."),
    "task_result": (ResultArguments, "Получить результат задачи по UUID из БД."),
    "submit_complaint": (
        SubmitArguments,
        "Отправить одну жалобу в ML-пайплайн. Только по просьбе пользователя.",
    ),
}

METRICS = {
    "processed_per_second": (
        'sum(rate(pipeline_worker_processed_total{result="ok"}[1m]))'
    ),
    "errors_per_second": (
        'sum(rate(pipeline_worker_processed_total{result="error"}[1m]))'
    ),
    "worker_memory_bytes": 'pipeline_process_resident_bytes{job="worker"}',
    "worker_in_flight": "pipeline_worker_in_flight",
    "inference_p95_seconds": (
        "histogram_quantile(0.95, "
        "sum by (le) (rate(pipeline_worker_inference_seconds_bucket[1m])))"
    ),
}


def definitions(allow_actions: bool) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": schema.model_json_schema(),
            },
        }
        for name, (schema, description) in TOOL_TYPES.items()
        if allow_actions or name != "submit_complaint"
    ]


def redact(value: str) -> str:
    value = re.sub(r"sk-[A-Za-z0-9_-]+", "[secret]", value)
    value = re.sub(r"(?i)bearer\s+[^\s\"',}]+", "Bearer [secret]", value)
    value = re.sub(r"(://)[^\s/@]+:[^\s/@]+@", r"\1[secret]@", value)
    return re.sub(
        r"(?i)(authorization|api[_-]?key|password|token)([\s\"':=]+)([^\s,}\"]+)",
        r"\1\2[secret]",
        value,
    )


class ToolContext:
    def __init__(
        self, app, client: httpx.AsyncClient, request_id: UUID, allow_actions: bool
    ):
        self.app = app
        self.settings = app.state.settings
        self.client = client
        self.request_id = request_id
        self.allow_actions = allow_actions
        self.submitted: dict[str, Any] | None = None

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in TOOL_TYPES:
            return {"error": "Unknown tool"}
        if name == "submit_complaint" and not self.allow_actions:
            return {"error": "Действия выключены. Включите разрешение в чате."}
        try:
            schema = TOOL_TYPES[name][0]
            validated = schema.model_validate(arguments)
            result = await getattr(self, name)(**validated.model_dump())
            logger.info("agent_tool_completed", extra={"fields": {"tool": name}})
            return result
        except ValidationError:
            return {"error": "Invalid tool arguments"}
        except QueueOverloadedError:
            return {"error": "Очередь заполнена. Повторите позже.", "retryable": True}
        except BrokerUnavailableError:
            return {"error": "Брокер недоступен. Подтверждение отправки не получено."}
        except Exception as exc:
            logger.warning(
                "agent_tool_failed",
                extra={"fields": {"tool": name, "error": type(exc).__name__}},
            )
            return {
                "error": "Источник недоступен или вернул некорректные данные.",
                "source": name,
            }

    async def system_health(self) -> dict[str, Any]:
        report = await build_health_report(self.app.state.db_engine)
        return {
            "checked_at": datetime.now(UTC).isoformat(),
            "database": report.model_dump(mode="json"),
            "api_process_memory_bytes": psutil.Process().memory_info().rss,
            "scope": "RAM относится к процессу API, не ко всему хосту.",
            "queue_limit": (
                self.settings.queue_max_length
                if self.settings.backpressure_enabled
                else None
            ),
            "worker_concurrency_per_replica": self.settings.worker_concurrency,
        }

    async def queue_status(self) -> dict[str, Any]:
        parsed = urlsplit(self.settings.rabbitmq_url)
        vhost = unquote(parsed.path[1:]) or "/"
        queue = quote(self.settings.task_queue_name, safe="")
        response = await self.client.get(
            f"{self.settings.agent_rabbitmq_management_url.rstrip('/')}"
            f"/api/queues/{quote(vhost, safe='')}/{queue}",
            auth=httpx.BasicAuth(
                unquote(parsed.username or "guest"),
                unquote(parsed.password or "guest"),
            ),
        )
        response.raise_for_status()
        data = response.json()
        if not all(
            isinstance(data.get(key), int) for key in ("messages_ready", "consumers")
        ):
            raise ValueError("RabbitMQ queue counters are missing")
        return {
            "checked_at": datetime.now(UTC).isoformat(),
            "queue": self.settings.task_queue_name,
            **{
                key: data.get(key)
                for key in (
                    "messages",
                    "messages_ready",
                    "messages_unacknowledged",
                    "consumers",
                    "state",
                    "message_stats",
                )
            },
        }

    async def pipeline_metrics(self) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for name, expression in METRICS.items():
            response = await self.client.get(
                f"{self.settings.agent_prometheus_url.rstrip('/')}/api/v1/query",
                params={"query": expression},
            )
            response.raise_for_status()
            data = response.json()
            if data.get("status") != "success":
                raise ValueError("Prometheus query failed")
            results[name] = data["data"]["result"][:20]
        return {
            "checked_at": datetime.now(UTC).isoformat(),
            "window": "1 minute",
            "metrics": results,
            "note": "Пустая серия означает отсутствие данных, не нулевую нагрузку.",
        }

    async def recent_logs(
        self, service: str, level: str, minutes: int, limit: int
    ) -> dict[str, Any]:
        selectors = [
            'service=~"api|worker|source"'
            if service == "all"
            else f'service="{service}"'
        ]
        if level != "all":
            selectors.append(f'level="{level}"')
        end = time.time_ns()
        response = await self.client.get(
            f"{self.settings.agent_loki_url.rstrip('/')}/loki/api/v1/query_range",
            params={
                "query": "{" + ",".join(selectors) + "}",
                "start": str(end - minutes * 60 * 1_000_000_000),
                "end": str(end),
                "limit": limit,
                "direction": "backward",
            },
        )
        response.raise_for_status()
        data = response.json()
        if data.get("status") != "success":
            raise ValueError("Loki query failed")
        entries = [
            {"timestamp_ns": timestamp, "line": redact(line)[:1500]}
            for stream in data["data"]["result"]
            for timestamp, line in stream["values"]
        ]
        entries.sort(key=lambda item: int(item["timestamp_ns"]), reverse=True)
        return {"minutes": minutes, "entries": entries[:limit]}

    async def submit_complaint(self, text: str) -> dict[str, Any]:
        if self.submitted is not None:
            return {**self.submitted, "note": "В этом сообщении жалоба уже отправлена."}
        task_id = uuid5(NAMESPACE_URL, f"cfpb-agent:{self.request_id}")
        payload = TaskRequest(text=text, task_id=task_id)
        task = TaskMessage(**payload.model_dump())
        with task_context(task_id):
            await publish_task(self.app.state.broker, self.settings, task)
        self.submitted = {
            "status": "accepted",
            "task_id": str(task_id),
            "note": "Брокер подтвердил приём. Это ещё не результат классификации.",
        }
        return self.submitted

    async def task_result(self, task_id: UUID) -> dict[str, Any]:
        result = await get_result(self.app.state.db_engine, task_id)
        if result is None:
            return {"task_id": str(task_id), "status": "unknown_or_pending"}
        return {"status": "completed", **result.model_dump(mode="json")}


def tool_content(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, allow_nan=False)
