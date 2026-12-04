from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from cfpb_complaint_classifier.agent.gateway import AgentError
from cfpb_complaint_classifier.agent.schemas import ChatRequest, ChatResponse

router = APIRouter()
CHAT_DIRECTORY = Path(__file__).parent.parent / "agent"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@router.get("/agent", include_in_schema=False)
async def chat_page() -> FileResponse:
    return FileResponse(CHAT_DIRECTORY / "chat.html")


@router.get("/agent/chat.css", include_in_schema=False)
async def chat_styles() -> FileResponse:
    return FileResponse(CHAT_DIRECTORY / "chat.css")


@router.get("/agent/chat.js", include_in_schema=False)
async def chat_script() -> FileResponse:
    return FileResponse(CHAT_DIRECTORY / "chat.js")


def operations_available(request: Request) -> bool:
    settings = request.app.state.settings

    if not settings.agent_ops_url or request.url.hostname not in LOCAL_HOSTS:
        return False

    origin = request.headers.get("origin")
    local_origin = f"{request.url.scheme}://{request.url.netloc}"
    return origin in (None, local_origin)


@router.post("/api/v1/agent/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        return await request.app.state.agent_service.chat(
            request.app,
            payload,
            allow_operations=operations_available(request),
        )
    except AgentError as exc:
        headers = {"Retry-After": "60"} if exc.status_code == 429 else None
        raise HTTPException(
            exc.status_code,
            exc.detail,
            headers=headers,
        ) from None
