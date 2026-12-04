from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

MAX_WORKER_REPLICAS = 2


class ScaleWorkers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    replicas: Annotated[int, Field(strict=True, ge=1, le=MAX_WORKER_REPLICAS)]


class SwitchModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Annotated[int, Field(strict=True, ge=1)]
