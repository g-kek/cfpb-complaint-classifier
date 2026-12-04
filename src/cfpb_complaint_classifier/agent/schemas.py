import base64
import binascii
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=6000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=10)
    image: str | None = Field(default=None, max_length=5_600_000)
    allow_actions: bool = False
    request_id: UUID = Field(default_factory=uuid4)

    @field_validator("image")
    @classmethod
    def validate_image(cls, value: str | None) -> str | None:
        if value is None:
            return None
        header, separator, encoded = value.partition(",")
        if not separator or header not in {
            "data:image/png;base64",
            "data:image/jpeg;base64",
            "data:image/webp;base64",
        }:
            raise ValueError("Use a PNG, JPEG or WebP data URL")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid image encoding") from exc
        if not data or len(data) > 4 * 1024 * 1024:
            raise ValueError("Image must be between 1 byte and 4 MiB")
        signatures = {
            "data:image/png;base64": data.startswith(b"\x89PNG\r\n\x1a\n"),
            "data:image/jpeg;base64": data.startswith(b"\xff\xd8\xff"),
            "data:image/webp;base64": (
                data.startswith(b"RIFF") and data[8:12] == b"WEBP"
            ),
        }
        if not signatures[header]:
            raise ValueError("Image signature does not match MIME type")
        return value

    @model_validator(mode="after")
    def limit_history(self) -> "ChatRequest":
        if sum(len(item.content) for item in self.history) + len(self.message) > 30000:
            raise ValueError("Conversation is too long; start a new chat")
        return self


class ToolStep(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class RunbookExcerpt(BaseModel):
    id: str
    title: str
    text: str


class ChatResponse(BaseModel):
    answer: str
    steps: list[ToolStep] = Field(default_factory=list)
    request_id: UUID
    sources: list[RunbookExcerpt] = Field(default_factory=list)
