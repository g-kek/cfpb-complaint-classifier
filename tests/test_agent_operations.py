import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from cfpb_complaint_classifier.agent import controller
from cfpb_complaint_classifier.agent.controller import (
    Controller,
    OperationError,
)
from cfpb_complaint_classifier.agent.runbook import retrieve
from cfpb_complaint_classifier.core.config import Settings

LOCAL_CHAT_URL = "http://localhost:8080/api/v1/agent/chat"


def model_call(name, arguments=None):
    return {
        "tool_calls": [
            {
                "id": name,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments or {}),
                },
            }
        ]
    }


def worker_state(replicas, version="1", *, healthy=True):
    return {
        "replicas": replicas,
        "healthy": replicas if healthy else 0,
        "workers": [
            {
                "name": f"worker-{index}",
                "health": "healthy" if healthy else "starting",
                "model_name": "cfpb-complaint-classifier",
                "model_version": version,
            }
            for index in range(1, replicas + 1)
        ],
    }


def test_runbook_retrieves_relevant_excerpts():
    assert retrieve("Hello!") == []
    assert retrieve("Как добавить воркера в очередь?")[0].id == "workers"
    assert retrieve("Переключи версию модели в MLflow")[0].id == "models"
    assert len(retrieve("версия воркер очередь логи")) == 2


@pytest.fixture
def agent_state(client):
    return client._transport.app.state


@pytest.mark.parametrize(
    ("controller_url", "url", "headers"),
    [
        ("", LOCAL_CHAT_URL, {}),
        ("http://controller", "/api/v1/agent/chat", {}),
        ("http://controller", LOCAL_CHAT_URL, {"Origin": "https://other.example"}),
    ],
)
async def test_chat_limits_operations_to_local_mode(
    client, agent_state, controller_url, url, headers
):
    agent_state.settings.agent_ops_url = controller_url
    service = agent_state.agent_service
    service.gateway.complete = AsyncMock(
        side_effect=[
            model_call("scale_workers", {"replicas": 2}),
            {"content": "Управление доступно при локальном запуске."},
        ]
    )
    service.client.request = AsyncMock()

    response = await client.post(
        url, json={"message": "Добавь воркер"}, headers=headers
    )

    assert response.status_code == 200
    data = response.json()
    assert data["sources"][0]["id"] == "workers"
    assert "error" in data["steps"][0]["result"]
    service.client.request.assert_not_awaited()

    tools = service.gateway.complete.await_args.args[1]
    assert "scale_workers" not in {tool["function"]["name"] for tool in tools}


@pytest.mark.parametrize(
    ("name", "arguments", "resource", "question", "expected_source"),
    [
        (
            "scale_workers",
            {"replicas": 2},
            "workers",
            "Добавь воркер",
            "workers",
        ),
        (
            "scale_workers",
            {"replicas": 1},
            "workers",
            "Убавь число воркеров",
            "workers",
        ),
        (
            "switch_model",
            {"version": 2},
            "models",
            "Смени версию модели 2",
            "models",
        ),
    ],
)
async def test_local_chat_runs_operation(
    client, agent_state, name, arguments, resource, question, expected_source
):
    agent_state.settings.agent_ops_url = "http://controller"
    service = agent_state.agent_service
    service.gateway.complete = AsyncMock(
        side_effect=[
            model_call(name, arguments),
            model_call(name, arguments),
            {"content": "Готово."},
        ]
    )
    service.client.request = AsyncMock(
        return_value=httpx.Response(200, json={"changed": True})
    )
    response = await client.post(
        LOCAL_CHAT_URL,
        json={"message": question},
        headers={"Origin": "http://localhost:8080"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["sources"][0]["id"] == expected_source
    assert data["steps"][0]["result"] == {"changed": True}
    assert "error" in data["steps"][1]["result"]
    service.client.request.assert_awaited_once()
    request = service.client.request.await_args
    assert request.args == ("PUT", "http://controller/" + resource)
    assert request.kwargs["json"] == arguments
    first_turn = service.gateway.complete.await_args_list[0].args
    assert data["sources"][0]["text"] in first_turn[0][0]["content"]
    assert name in {tool["function"]["name"] for tool in first_turn[1]}


@pytest.fixture
def control():
    implementation = Controller(Settings(_env_file=None), "cfpb-test")
    implementation.registry = Mock()
    current_version = SimpleNamespace(version="1")
    alias_lookup = implementation.registry.get_model_version_by_alias
    alias_lookup.return_value = current_version
    implementation.registry.get_model_version.return_value = SimpleNamespace(
        status="READY"
    )
    implementation.deploy = Mock()
    return implementation


def test_controller_lists_versions_and_verifies_scale(control):
    control.registry.search_model_versions.return_value = [
        SimpleNamespace(version="1", status="READY"),
        SimpleNamespace(version="2", status="PENDING_REGISTRATION"),
        SimpleNamespace(version="3", status="READY"),
    ]
    assert control.models()["ready_versions"] == [3, 1]
    control.workers = Mock(side_effect=[worker_state(1), worker_state(2)])
    assert control.scale(2)["replicas"] == 2
    control.deploy.assert_called_once_with(2, recreate=False)
    control.workers = Mock(return_value=worker_state(1))
    assert not control.scale(1)["changed"]


def test_controller_rolls_back_scale(control):
    control.workers = Mock(
        side_effect=[
            worker_state(1),
            worker_state(2, healthy=False),
            worker_state(1),
        ]
    )
    with pytest.raises(OperationError, match="восстановлено"):
        control.scale(2)
    assert control.deploy.call_args_list == [
        call(2, recreate=False),
        call(1, recreate=False),
    ]


def test_controller_switches_all_workers(control):
    control.workers = Mock(side_effect=[worker_state(2), worker_state(2, "2")])
    result = control.switch(2)
    assert result["replicas"] == 2
    assert result["model_version"] == "2"
    assert result["previous_version"] == "1"
    control.registry.set_registered_model_alias.assert_called_once_with(
        control.model, "champion", "2"
    )
    control.deploy.assert_called_once_with(2, recreate=True)


def test_controller_rolls_back_failed_model_switch(control):
    control.workers = Mock(
        side_effect=[
            worker_state(2),
            worker_state(2, "2", healthy=False),
            worker_state(2),
        ]
    )
    with pytest.raises(OperationError, match="Версия 1 восстановлена"):
        control.switch(2)
    assert control.registry.set_registered_model_alias.call_args_list == [
        call(control.model, "champion", "2"),
        call(control.model, "champion", "1"),
    ]
    assert control.deploy.call_args_list == [
        call(2, recreate=True),
        call(2, recreate=True),
    ]


def test_controller_rejects_missing_model_and_mismatched_workers(control):
    control.registry.get_model_version.side_effect = MlflowException(
        "Not found", RESOURCE_DOES_NOT_EXIST
    )
    with pytest.raises(OperationError, match="нет версии"):
        control.switch(3)
    control.workers = Mock(return_value=worker_state(1, "3"))
    with pytest.raises(OperationError, match="синхронизируйте"):
        control.scale(2)
    control.deploy.assert_not_called()


@pytest.mark.parametrize("as_array", [True, False])
def test_controller_reads_worker_status(control, monkeypatch, as_array):
    worker = {"Name": "worker-1", "Health": "healthy", "ID": "abc"}
    compose_output = json.dumps([worker] if as_array else worker)
    docker = Mock(
        side_effect=[
            compose_output,
            json.dumps(
                {
                    "model_name": "cfpb-complaint-classifier",
                    "model_version": "1",
                }
            ),
        ]
    )
    monkeypatch.setattr(controller, "docker", docker)
    assert control.workers() == worker_state(1)
    assert docker.call_args.args[0:2] == ("exec", "abc")


async def test_controller_routes_validate_mutation(monkeypatch, control):
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "cfpb-test")
    monkeypatch.setattr(controller, "Controller", Mock(return_value=control))
    control.workers = Mock(return_value=worker_state(1))
    control.scale = Mock(return_value=worker_state(2))
    control.switch = Mock(side_effect=OperationError("Версия не готова."))
    control.models = Mock(return_value={"ready_versions": [1]})
    transport = httpx.ASGITransport(app=controller.create_app())
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://ops",
    ) as client:
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/workers")).json()["replicas"] == 1
        invalid = await client.put("/workers", json={"replicas": 0})
        assert invalid.status_code == 422
        assert (await client.put("/workers", json={"replicas": 2})).json()[
            "replicas"
        ] == 2
        assert (await client.get("/models")).json()["ready_versions"] == [1]
        failed = await client.put("/models", json={"version": 2})
        assert failed.status_code == 409
        assert failed.json()["detail"] == "Версия не готова."
    control.scale.assert_called_once_with(2)
