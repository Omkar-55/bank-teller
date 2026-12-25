"""The web API: how other programs talk to the agent."""

import logging
import os
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from bank_teller.limits import RateLimited, VisitorLimit, check_daily_limit
from bank_teller.service import handle_message
from bank_teller.store import MemoryStore, PostgresStore, UnknownConversation

log = logging.getLogger(__name__)

app = FastAPI(title="Bank Teller")

MAX_MESSAGE_CHARS = 2000  # every message is paid for again on later turns (D42)


class ChatRequest(BaseModel):
    # A misspelled field is an error, not a silently new chat.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = None  # leave out to start a new chat


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    sources: list[str]
    escalated: bool


@lru_cache  # build it once, then every request shares it
def get_store() -> MemoryStore | PostgresStore:
    url = os.environ.get("DATABASE_URL")
    return PostgresStore(url) if url else MemoryStore()


visitor_limit = VisitorLimit()


def limit_chat(request: Request, store=Depends(get_store)) -> None:
    """Runs before /chat: refuses with 429 before any tokens are spent."""
    try:
        # Behind a hosting proxy this must be set up to see the real address (M9).
        visitor_limit.check(request.client.host)
        check_daily_limit(store)
    except RateLimited as err:
        raise HTTPException(429, detail=str(err), headers={"Retry-After": str(err.retry_after)}) from None


@app.get("/health")
def health() -> dict[str, str]:
    """Is the app running? Deliberately checks nothing else (D40)."""
    return {"status": "ok"}


@app.get("/ready")
def ready(store=Depends(get_store)) -> dict[str, str]:
    """Can the app reach where it keeps chats? (D40)"""
    try:
        store.ping()
    except Exception:
        # The details go to our log, never to the caller.
        log.exception("store not reachable")
        raise HTTPException(status_code=503, detail="not ready") from None
    return {"status": "ready", "store": type(store).__name__}


# Plain "def", not "async def": the model call blocks, so FastAPI runs it on a worker thread.
@app.post("/chat", dependencies=[Depends(limit_chat)])
def chat(request: ChatRequest, store=Depends(get_store)) -> ChatResponse:
    try:
        conversation_id, answer = handle_message(store, request.conversation_id, request.message)
    except UnknownConversation:
        raise HTTPException(status_code=404, detail="unknown conversation") from None
    return ChatResponse(
        conversation_id=conversation_id,
        reply=answer.text,
        sources=list(answer.sources),
        escalated=answer.escalated,
    )
