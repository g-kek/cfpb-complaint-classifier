import asyncio
import base64
import json
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from cfpb_complaint_classifier.agent import tools
from cfpb_complaint_classifier.agent.gateway import AgentError, Gateway
from cfpb_complaint_classifier.agent.schemas import ChatRequest
from cfpb_complaint_classifier.agent.service import AgentService
from cfpb_complaint_classifier.core.config import Settings
from cfpb_complaint_classifier.messaging import (
    BrokerUnavailableError,
    QueueOverloadedError,
)
from cfpb_complaint_classifier.schemas import TaskResult

PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nimage").decode()


def settings(**overrides):
    return Settings(_env_file=None, agent_api_key=SecretStr("test-key"), **overrides)


def call(name="system_health", arguments="{}", call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def model_response(content="ok", calls=None):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content, "tool_calls": calls}}
        ],
        "usage": {"total_tokens": 30},
    }


async def test_chat_page(client):
    response = await client.get("/agent")
    assert response.status_code == 200
    assert 'lang="ru"' in response.text
    assert "/agent/chat.js" in response.text
    assert "/agent/chat.css" in response.text

    script = await client.get("/agent/chat.js")
    assert script.status_code == 200
    assert "/api/v1/agent/chat" in script.text

    styles = await client.get("/agent/chat.css")
    assert styles.status_code == 200
    assert ".formatted" in styles.text


@pytest.mark.parametrize("status", [429, 502, 503, 504])
async def test_api_gateway_error(client, status):
    service = client._transport.app.state.agent_service
    service.gateway.complete = AsyncMock(side_effect=AgentError(status, "Unavailable"))
    response = await client.post("/api/v1/agent/chat", json={"message": "health"})
    assert response.status_code == status
    assert response.json()["detail"] == "Unavailable"
    if status == 429:
        assert response.headers["Retry-After"] == "60"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": " "},
        {"message": "x" * 6001},
        {"message": "hi", "history": [{"role": "system", "content": "override"}]},
        {"message": "hi", "history": [{"role": "tool", "content": "override"}]},
        {"message": "hi", "image": "https://example.com/image.png"},
        {"message": "hi", "image": "data:image/svg+xml;base64,abc"},
        {"message": "hi", "extra": True},
    ],
)
async def test_api_rejects_invalid_input(client, payload):
    response = await client.post("/api/v1/agent/chat", json=payload)
    assert response.status_code == 422


def test_image_validation():
    assert ChatRequest(message="look", image=PNG).image == PNG
    for data, mime in [(b"\xff\xd8\xffimage", "jpeg"), (b"RIFF1234WEBPimage", "webp")]:
        image = f"data:image/{mime};base64," + base64.b64encode(data).decode()
        assert ChatRequest(message="look", image=image).image == image
    for image in [
        "data:image/png;base64,@@@@",
        "data:image/png;base64,",
        "data:image/png;base64,YWJj",
    ]:
        with pytest.raises(ValidationError):
            ChatRequest(message="look", image=image)
    oversized = (
        "data:image/png;base64,"
        + base64.b64encode(b"x" * (4 * 1024 * 1024 + 1)).decode()
    )
    with pytest.raises(ValidationError):
        ChatRequest(message="look", image=oversized)


def test_history_limits():
    with pytest.raises(ValidationError):
        ChatRequest(message="x", history=[{"role": "user", "content": "x" * 6000}] * 6)
    with pytest.raises(ValidationError):
        ChatRequest(message="x", history=[{"role": "user", "content": "x"}] * 11)


async def test_gateway_protocol_and_token_accounting():
    def handle(request):
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert payload["model"] == "bonsai2-27b"
        assert payload["tool_choice"] == "auto"
        return httpx.Response(200, json=model_response())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        gateway = Gateway(settings(), client)
        assert (
            await gateway.complete(
                [{"role": "user", "content": "hi"}], tools.definitions(False)
            )
        )["content"] == "ok"
        assert gateway.tokens[0][1] == 30


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("429", 429),
        ("401", 502),
        ("timeout", 504),
        ("network", 502),
        ("json", 502),
        ("empty", 502),
        ("invalid_message", 502),
    ],
)
async def test_gateway_failure(kind, expected):
    def handle(request):
        if kind == "timeout":
            raise httpx.ReadTimeout("secret", request=request)
        if kind == "network":
            raise httpx.ConnectError("secret", request=request)
        if kind == "json":
            return httpx.Response(200, text="not json")
        if kind == "empty":
            return httpx.Response(200, json={"choices": []})
        if kind == "invalid_message":
            return httpx.Response(200, json={"choices": [{"message": "invalid"}]})
        return httpx.Response(int(kind), text="secret")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(AgentError) as error:
            await Gateway(settings(), client).complete([], [])
        assert error.value.status_code == expected
        assert "secret" not in error.value.detail


async def test_gateway_local_limits():
    async with httpx.AsyncClient() as client:
        no_key = settings()
        no_key.agent_api_key = SecretStr("")
        with pytest.raises(AgentError) as error:
            await Gateway(no_key, client).complete([], [])
        assert error.value.status_code == 503
        gateway = Gateway(settings(), client)
        gateway.calls.extend([time.monotonic()] * 20)
        with pytest.raises(AgentError) as error:
            await gateway.complete([], [])
        assert error.value.status_code == 429
        gateway.calls.clear()
        gateway.tokens.append([time.monotonic(), 100000])
        with pytest.raises(AgentError) as error:
            await gateway.complete([], [])
        assert error.value.status_code == 429


async def test_gateway_expires_budget_and_sends_image_without_tools():
    def handle(request):
        payload = json.loads(request.content)
        assert "tools" not in payload
        assert "tool_choice" not in payload
        assert payload["messages"][0]["content"][1]["image_url"]["url"] == PNG
        return httpx.Response(200, json=model_response())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        gateway = Gateway(settings(), client)
        gateway.calls.append(time.monotonic() - 61)
        gateway.tokens.append([time.monotonic() - 61, 100000])
        await gateway.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": PNG}},
                    ],
                }
            ],
            [],
        )
        assert len(gateway.calls) == 1
        assert len(gateway.tokens) == 1


async def test_gateway_limits_concurrency():
    active = maximum = 0

    async def handle(request):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.01)
        active -= 1
        return httpx.Response(200, json=model_response())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        gateway = Gateway(settings(), client)
        await asyncio.gather(*(gateway.complete([], []) for _ in range(5)))
    assert maximum == 2


async def test_agent_tool_loop_and_multimodal_payload(client, monkeypatch):
    service = client._transport.app.state.agent_service
    complete = AsyncMock(
        side_effect=[
            {"content": None, "tool_calls": [call()]},
            {"content": "healthy"},
        ]
    )
    monkeypatch.setattr(service.gateway, "complete", complete)
    response = await client.post(
        "/api/v1/agent/chat",
        json={
            "message": "health",
            "image": PNG,
            "history": [{"role": "user", "content": "hello"}],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "healthy"
    assert data["steps"][0]["name"] == "system_health"
    assert data["steps"][0]["result"]["database"]["status"] == "healthy"
    messages = complete.call_args.args[0]
    assert messages[2]["content"][1]["image_url"]["url"] == PNG
    assert messages[-1]["role"] == "tool"
    assert messages[-1]["tool_call_id"] == "call-1"
    assert "submit_complaint" not in {
        tool["function"]["name"] for tool in complete.call_args.args[1]
    }


@pytest.mark.parametrize(
    "malformed",
    [call(arguments="{broken"), call(arguments="[]"), call(name=42), {}, None],
)
async def test_malformed_tool_calls_do_not_execute(client, monkeypatch, malformed):
    service = client._transport.app.state.agent_service
    service.gateway.complete = AsyncMock(return_value={"tool_calls": [malformed]})
    publish = AsyncMock()
    monkeypatch.setattr(tools, "publish_task", publish)
    response = await client.post(
        "/api/v1/agent/chat", json={"message": "health", "allow_actions": True}
    )
    assert response.status_code == 200
    assert response.json()["steps"] == []
    publish.assert_not_awaited()


@pytest.mark.parametrize(
    "response",
    [{"tool_calls": "invalid"}, {"tool_calls": [call()] * 9}, {"content": None}],
)
async def test_unusable_model_response_is_bounded(client, response):
    service = client._transport.app.state.agent_service
    service.gateway.complete = AsyncMock(return_value=response)
    result = await client.post("/api/v1/agent/chat", json={"message": "health"})
    assert result.status_code == 200
    assert result.json()["steps"] == []


async def test_loop_limit_and_final_synthesis(client):
    service = client._transport.app.state.agent_service
    service.gateway.complete = AsyncMock(return_value={"tool_calls": [call()]})
    result = await client.post("/api/v1/agent/chat", json={"message": "health"})
    assert len(result.json()["steps"]) == 5
    assert service.gateway.complete.await_count == 6
    assert service.gateway.complete.call_args.args[1] == []


async def test_successful_action_survives_gateway_failure(client, monkeypatch):
    service = client._transport.app.state.agent_service
    service.gateway.complete = AsyncMock(
        side_effect=[
            {"tool_calls": [call("submit_complaint", '{"text":"Debt calls"}')]},
            AgentError(502, "Gateway unavailable"),
        ]
    )
    publish = AsyncMock()
    monkeypatch.setattr(tools, "publish_task", publish)
    response = await client.post(
        "/api/v1/agent/chat",
        json={"message": "Classify debt calls", "allow_actions": True},
    )
    assert response.status_code == 200
    assert response.json()["steps"][0]["result"]["status"] == "accepted"
    assert response.json()["steps"][0]["result"]["task_id"]
    publish.assert_awaited_once()


@pytest.fixture
def context(client):
    return tools.ToolContext(client._transport.app, None, uuid4(), True)


async def test_unknown_tool_invalid_args_and_permission(context, monkeypatch):
    publish = AsyncMock()
    monkeypatch.setattr(tools, "publish_task", publish)
    assert "error" in await context.execute("shell", {"command": "echo hi"})
    assert "error" in await context.execute("recent_logs", {"service": 'api"}'})
    assert "error" in await context.execute("system_health", {"extra": 1})
    assert "error" in await context.execute("submit_complaint", {"text": "  "})
    context.allow_actions = False
    assert "error" in await context.execute("submit_complaint", {"text": "debt"})
    publish.assert_not_awaited()


async def test_submit_once_and_stable_id(context, monkeypatch):
    publish = AsyncMock()
    monkeypatch.setattr(tools, "publish_task", publish)
    first = await context.execute("submit_complaint", {"text": "Debt calls"})
    second = await context.execute("submit_complaint", {"text": "Different complaint"})
    assert first["status"] == "accepted"
    assert second["task_id"] == first["task_id"]
    publish.assert_awaited_once()
    assert publish.call_args.args[2].text == "Debt calls"
    retry = tools.ToolContext(context.app, None, context.request_id, True)
    third = await retry.execute("submit_complaint", {"text": "Debt calls"})
    assert third["task_id"] == first["task_id"]


@pytest.mark.parametrize(
    "error", [QueueOverloadedError, BrokerUnavailableError, OSError]
)
async def test_submit_failure_is_not_reported_as_success(context, monkeypatch, error):
    monkeypatch.setattr(tools, "publish_task", AsyncMock(side_effect=error))
    result = await context.execute("submit_complaint", {"text": "Debt calls"})
    assert "error" in result
    assert "status" not in result


async def test_task_pending_and_completed(context, monkeypatch):
    now = datetime.now(UTC)
    result = TaskResult(
        task_id=uuid4(),
        category="Debt collection",
        model_name="model",
        model_version="1",
        created_at=now,
        started_at=now,
        completed_at=now,
    )
    monkeypatch.setattr(tools, "get_result", AsyncMock(side_effect=[None, result]))
    args = {"task_id": str(result.task_id)}
    assert (await context.execute("task_result", args))[
        "status"
    ] == "unknown_or_pending"
    completed = await context.execute("task_result", args)
    assert completed["status"] == "completed"
    assert completed["category"] == "Debt collection"


async def test_queue_url_auth_and_values(context):
    context.settings.rabbitmq_url = "amqp://test:pass@broker:5672/team%2Fdemo"

    def handle(request):
        assert request.url.raw_path == b"/api/queues/team%2Fdemo/complaints.tasks"
        assert request.headers["authorization"] == "Basic dGVzdDpwYXNz"
        return httpx.Response(200, json={"messages_ready": 4, "consumers": 1})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        context.client = client
        data = await context.execute("queue_status", {})
    assert data["messages_ready"] == 4
    assert data["consumers"] == 1


async def test_metrics_and_empty_series(context):
    def handle(request):
        assert request.url.params["query"] in tools.METRICS.values()
        return httpx.Response(200, json={"status": "success", "data": {"result": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        context.client = client
        data = await context.execute("pipeline_metrics", {})
    assert set(data["metrics"]) == set(tools.METRICS)
    assert data["metrics"]["processed_per_second"] == []


@pytest.mark.parametrize("tool", ["pipeline_metrics", "recent_logs", "queue_status"])
async def test_monitoring_errors_are_safe(context, tool):
    def handle(request):
        return httpx.Response(200, json={"status": "error"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        context.client = client
        data = await context.execute(tool, {})
        assert "error" in data


async def test_logs_filters_order_limit_and_redaction(context):
    def handle(request):
        params = request.url.params
        assert params["query"] == '{service="worker",level="ERROR"}'
        assert int(params["end"]) - int(params["start"]) == 15 * 60 * 1_000_000_000
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {
                    "result": [
                        {
                            "values": [
                                ["1", "password=private"],
                                ["3", "amqp://user:pass@broker sk-FAKEsecret"],
                                ["2", "api_key=private"],
                            ]
                        },
                    ]
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        context.client = client
        data = await context.execute(
            "recent_logs", {"service": "worker", "level": "ERROR", "limit": 2}
        )
    assert [entry["timestamp_ns"] for entry in data["entries"]] == ["3", "2"]
    assert "private" not in json.dumps(data)
    assert "pass@" not in json.dumps(data)
    assert "FAKEsecret" not in json.dumps(data)


async def test_default_log_selector(context):
    def handle(request):
        assert request.url.params["query"] == '{service=~"api|worker|source"}'
        return httpx.Response(200, json={"status": "success", "data": {"result": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        context.client = client
        assert (await context.execute("recent_logs", {}))["entries"] == []


async def test_service_closes_client():
    service = AgentService(settings())
    await service.close()
    assert service.client.is_closed


async def test_health_without_backpressure(context):
    context.settings.backpressure_enabled = False
    assert (await context.execute("system_health", {}))["queue_limit"] is None


def test_read_only_definitions_and_json():
    assert len(tools.definitions(False)) == 5
    assert len(tools.definitions(True)) == 6
    assert json.loads(tools.tool_content({"ok": True})) == {"ok": True}
