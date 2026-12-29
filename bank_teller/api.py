"""The web API: how other programs talk to the agent."""

import json
import logging
import os
import queue
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bank_teller import logs
from bank_teller.agent import StaleCard

from bank_teller.limits import RateLimited, VisitorLimit, check_daily_limit
from bank_teller.service import handle_message
from bank_teller.store import MemoryStore, PostgresStore, UnknownConversation

logs.setup()
log = logging.getLogger(__name__)

app = FastAPI(title="Bank Teller")

MAX_MESSAGE_CHARS = 2000  # every message is paid for again on later turns (D42)


class Identity(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    email: str = Field(default="", max_length=80)
    date_of_birth: str = Field(default="", max_length=20)
    phone_number: str = Field(default="", max_length=30)


class CardAnswer(BaseModel):
    """What the customer picked on a card. Only the fields for that card type are set."""

    model_config = ConfigDict(extra="forbid")

    component_id: str = Field(max_length=40)
    choice: str | None = Field(default=None, max_length=80)
    identity: Identity | None = None
    charges: dict[str, str] | None = Field(default=None, max_length=50)
    card_in_possession: bool = False
    pin_safe: bool = False
    approved: bool = False
    statement: bool = False


class ChatRequest(BaseModel):
    # A misspelled field is an error, not a silently new chat.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str | None = Field(default=None, min_length=1, max_length=MAX_MESSAGE_CHARS)
    response: CardAnswer | None = None  # instead of message: the answer to a card
    conversation_id: str | None = None  # leave out to start a new chat

    @model_validator(mode="after")
    def one_of_message_or_response(self):
        if (self.message is None) == (self.response is None):
            raise ValueError("send either message or response")
        if self.response and not self.conversation_id:
            raise ValueError("a response needs its conversation_id")
        return self


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    sources: list[str]
    escalated: bool
    components: list[dict] = []


@lru_cache  # build it once, then every request shares it
def get_store() -> MemoryStore | PostgresStore:
    url = os.environ.get("DATABASE_URL")
    return PostgresStore(url) if url else MemoryStore()


visitor_limit = VisitorLimit()


def visitor_address(request: Request) -> str:
    """Who is asking, for the per-visitor limit.

    Behind a hosting proxy the connection comes from the proxy, which adds the real
    address at the END of X-Forwarded-For. Earlier entries are whatever the caller
    sent, so they are ignored. Set TRUST_PROXY only where such a proxy exists (D66).
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    if os.environ.get("TRUST_PROXY") and forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host


def limit_chat(request: Request, store=Depends(get_store)) -> None:
    """Runs before /chat: refuses with 429 before any tokens are spent."""
    try:
        visitor_limit.check(visitor_address(request))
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


def run_turn(store, request: ChatRequest, on_event=None) -> ChatResponse:
    conversation_id, answer = handle_message(
        store, request.conversation_id, request.message,
        response=request.response.model_dump() if request.response else None, on_event=on_event,
    )
    return ChatResponse(
        conversation_id=conversation_id,
        reply=answer.text,
        sources=list(answer.sources),
        escalated=answer.escalated,
        components=list(answer.components),
    )


ERRORS = {UnknownConversation: (404, "unknown conversation"), StaleCard: (409, "that card has expired")}


# Plain "def", not "async def": the model call blocks, so FastAPI runs it on a worker thread.
@app.post("/chat", dependencies=[Depends(limit_chat)])
def chat(request: ChatRequest, store=Depends(get_store)) -> ChatResponse:
    try:
        return run_turn(store, request)
    except tuple(ERRORS) as err:
        status, detail = ERRORS[type(err)]
        raise HTTPException(status, detail=detail) from None
    except Exception:
        log.exception("chat turn failed")
        raise


@app.post("/chat/stream", dependencies=[Depends(limit_chat)])
def chat_stream(request: ChatRequest, store=Depends(get_store)) -> StreamingResponse:
    """The same turn as /chat, sent as it happens (server-sent events).

    Events: status, delta, reset, then done (the /chat response) or error.
    """
    events: queue.Queue = queue.Queue()

    def work() -> None:  # keeps going, and saves, even if the browser leaves
        try:
            done = run_turn(store, request, on_event=lambda kind, value: events.put((kind, value)))
            events.put(("done", done.model_dump()))
        except tuple(ERRORS) as err:
            events.put(("error", ERRORS[type(err)][1]))
        except Exception:
            log.exception("streamed turn failed")
            events.put(("error", "something went wrong"))

    def send():
        threading.Thread(target=work, daemon=True).start()
        while True:
            kind, value = events.get()
            yield f"event: {kind}\ndata: {json.dumps(value)}\n\n"
            if kind in ("done", "error"):
                return

    return StreamingResponse(send(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# The web page. Mounted last, so the routes above are matched first.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="web")
