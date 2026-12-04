from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from cfpb_complaint_classifier.agent.gateway import AgentError
from cfpb_complaint_classifier.agent.schemas import ChatRequest, ChatResponse

router = APIRouter()


@router.get("/agent", include_in_schema=False)
async def chat_page() -> FileResponse:
    return FileResponse(Path(__file__).parent.parent / "agent" / "chat.html")


@router.post("/api/v1/agent/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        return await request.app.state.agent_service.chat(request.app, payload)
    except AgentError as exc:
        headers = {"Retry-After": "60"} if exc.status_code == 429 else None
        raise HTTPException(exc.status_code, exc.detail, headers=headers) from None
