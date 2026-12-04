import asyncio
import json
import logging
import os
import subprocess
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from cfpb_complaint_classifier.agent.operations import (
    MAX_WORKER_REPLICAS,
    ScaleWorkers,
    SwitchModel,
)
from cfpb_complaint_classifier.core.config import Settings

logger = logging.getLogger(__name__)
WORKER_MODEL_REQUEST = (
    "import urllib.request; "
    "print(urllib.request.urlopen('http://127.0.0.1:8001/model', timeout=3)"
    ".read().decode())"
)
DOCKER_TIMEOUT = 150


class OperationError(Exception):
    def __init__(self, detail: str, status: int = 409):
        super().__init__(detail)
        self.status = status


def docker(*args: str, timeout: int = DOCKER_TIMEOUT) -> str:
    try:
        result = subprocess.run(
            ["/usr/local/bin/docker", *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("docker_operation_failed: %s", type(exc).__name__)
        raise OperationError(
            "Не удалось выполнить операцию Docker.",
            503,
        ) from None

    return result.stdout


class Controller:
    def __init__(self, settings: Settings, project: str):
        self.model = settings.mlflow_model_name
        self.alias = settings.mlflow_model_alias
        self.registry = MlflowClient(
            tracking_uri=settings.mlflow_tracking_uri,
            registry_uri=settings.mlflow_tracking_uri,
        )
        self.compose = (
            "compose",
            "--project-name",
            project,
            "--project-directory",
            "/workspace",
            "--file",
            "/workspace/docker-compose.yml",
        )

    def workers(self) -> dict[str, Any]:
        stdout = docker(
            *self.compose,
            "ps",
            "--status",
            "running",
            "--format",
            "json",
            "worker",
            timeout=10,
        ).strip()

        containers = (
            json.loads(stdout)
            if stdout.startswith("[")
            else [json.loads(line) for line in stdout.splitlines()]
        )

        workers = []

        for container in containers:
            worker = {"name": container["Name"], "health": container["Health"]}

            if worker["health"] == "healthy":
                model = docker(
                    "exec",
                    container["ID"],
                    "python",
                    "-c",
                    WORKER_MODEL_REQUEST,
                    timeout=10,
                )
                worker.update(json.loads(model))

            workers.append(worker)

        healthy = sum(worker["health"] == "healthy" for worker in workers)
        return {
            "replicas": len(workers),
            "healthy": healthy,
            "workers": workers,
        }

    def current_version(self) -> str:
        version = self.registry.get_model_version_by_alias(
            self.model,
            self.alias,
        )
        return str(version.version)

    def models(self) -> dict[str, Any]:
        model_filter = f"name = '{self.model}'"
        versions = self.registry.search_model_versions(model_filter)

        return {
            "model_name": self.model,
            "alias": self.alias,
            "current_version": self.current_version(),
            "ready_versions": sorted(
                (
                    int(version.version)
                    for version in versions
                    if version.status == "READY"
                ),
                reverse=True,
            ),
        }

    def deploy(self, replicas: int, *, recreate: bool) -> None:
        docker(
            *self.compose,
            "up",
            "-d",
            "--wait",
            "--wait-timeout",
            "90",
            "--no-build",
            "--no-deps",
            f"--scale=worker={replicas}",
            "--force-recreate" if recreate else "--no-recreate",
            "worker",
        )

    def require_healthy_workers(self) -> dict[str, Any]:
        state = self.workers()

        if not 1 <= state["replicas"] <= MAX_WORKER_REPLICAS:
            raise OperationError("Поддерживаются 1 или 2 реплики worker.")

        if state["healthy"] != state["replicas"]:
            raise OperationError("Дождитесь готовности всех реплик worker.")

        return state

    def runs_version(
        self,
        state: dict[str, Any],
        replicas: int,
        version: str,
    ) -> bool:
        return state["replicas"] == state["healthy"] == replicas and all(
            worker.get("model_name") == self.model
            and worker.get("model_version") == version
            for worker in state["workers"]
        )

    def verified_workers(self, replicas: int, version: str) -> dict[str, Any]:
        state = self.workers()

        if not self.runs_version(state, replicas, version):
            raise OperationError(
                "Реплики worker не подтвердили ожидаемую версию модели."
            )

        return state

    def scale(self, replicas: int) -> dict[str, Any]:
        previous = self.require_healthy_workers()
        count = previous["replicas"]
        version = self.current_version()

        if not self.runs_version(previous, count, version):
            raise OperationError(
                "Сначала синхронизируйте версию воркеров с алиасом MLflow."
            )

        if count == replicas:
            return {**previous, "changed": False}

        try:
            self.deploy(replicas, recreate=False)
            state = self.verified_workers(replicas, version)
        except OperationError:
            try:
                self.deploy(count, recreate=False)
                self.verified_workers(count, version)
            except OperationError:
                raise OperationError(
                    "Масштабирование не завершилось. "
                    "Прежнее число реплик не подтверждено.",
                    503,
                ) from None
            raise OperationError(
                "Сбой масштабирования. Прежнее число реплик восстановлено.",
                503,
            ) from None

        return {**state, "changed": True, "previous_replicas": count}

    def switch(self, version: int) -> dict[str, Any]:
        target = str(version)

        try:
            candidate = self.registry.get_model_version(self.model, target)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            raise OperationError(
                f"В MLflow нет версии {target}.",
                404,
            ) from None

        if candidate.status != "READY":
            raise OperationError(f"Версия {target} ещё не готова.")

        previous = self.require_healthy_workers()
        replicas = previous["replicas"]
        original = self.current_version()

        if original == target and self.runs_version(
            previous,
            replicas,
            target,
        ):
            return {**previous, "changed": False, "model_version": target}

        try:
            self.registry.set_registered_model_alias(
                self.model,
                self.alias,
                target,
            )
            self.deploy(replicas, recreate=True)
            state = self.verified_workers(replicas, target)
        except (MlflowException, OperationError):
            try:
                self.registry.set_registered_model_alias(
                    self.model, self.alias, original
                )
                self.deploy(replicas, recreate=True)
                self.verified_workers(replicas, original)
            except (MlflowException, OperationError):
                raise OperationError(
                    "Смена модели не завершилась. "
                    "Восстановление прежней версии не подтверждено.",
                    503,
                ) from None
            raise OperationError(
                f"Сбой смены модели. Версия {original} восстановлена.",
                503,
            ) from None

        return {
            **state,
            "changed": True,
            "model_version": target,
            "previous_version": original,
            "alias": self.alias,
        }


def create_app() -> FastAPI:
    settings = Settings(_env_file=None)
    controller = Controller(settings, os.environ["COMPOSE_PROJECT_NAME"])
    lock = asyncio.Lock()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    async def execute(action: Callable, *args: Any) -> dict[str, Any]:
        async with lock:
            try:
                return await asyncio.to_thread(action, *args)
            except OperationError as exc:
                raise HTTPException(exc.status, str(exc)) from None
            except MlflowException:
                logger.warning("mlflow_registry_unavailable")
                raise HTTPException(
                    503, "Не удалось выполнить запрос к MLflow."
                ) from None

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/workers")
    async def workers() -> dict[str, Any]:
        return await execute(controller.workers)

    @app.put("/workers")
    async def scale(body: ScaleWorkers) -> dict[str, Any]:
        return await execute(controller.scale, body.replicas)

    @app.get("/models")
    async def models() -> dict[str, Any]:
        return await execute(controller.models)

    @app.put("/models")
    async def switch(body: SwitchModel) -> dict[str, Any]:
        return await execute(controller.switch, body.version)

    return app
