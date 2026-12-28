"""Where chats are kept between messages (D33, D38).

    with store.open(conversation_id) as chat:   # None starts a new chat
        ... change chat, append to chat.new_messages and chat.audit ...

Everything is saved together when the block ends. If it raises, nothing is.
A second message for the same chat waits until the first one is saved.
"""

import copy
import threading
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from bank_teller.audit import AuditEntry


class UnknownConversation(Exception):
    """No chat has this id."""


@dataclass(frozen=True)
class Message:
    payload: dict  # exactly what the model sees
    content: str = ""  # what a person would read
    citations: tuple[str, ...] = ()
    model: str | None = None
    thinking: bool | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None

    @property
    def role(self) -> str:
        return self.payload["role"]


@dataclass
class Conversation:
    id: str
    thinking: bool
    user_id: str | None = None  # set once the customer is verified
    failed_verifications: int = 0
    escalated: bool = False
    retrieved_docs: dict[str, str] = field(default_factory=dict)
    bank_actions: list[dict] = field(default_factory=list)  # approved changes to the bank
    pending: dict | None = None  # the card waiting for an answer
    history: list[dict] = field(default_factory=list)  # saved payloads, oldest first
    new_messages: list[Message] = field(default_factory=list)  # added this turn
    audit: list[AuditEntry] = field(default_factory=list)  # added this turn


class MemoryStore:
    """For tests and local runs: gone when the program stops."""

    def __init__(self) -> None:
        self.chats: dict[str, Conversation] = {}
        self.audit_log: dict[str, list[AuditEntry]] = defaultdict(list)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._sent: list[datetime] = []  # when each customer message was saved

    def ping(self) -> None:
        """Nothing to reach: the chats live in this program."""

    def messages_since(self, start: datetime) -> int:
        """How many customer messages were saved since then."""
        return sum(at >= start for at in self._sent)

    @contextmanager
    def open(self, conversation_id: str | None, *, thinking: bool = True):
        if conversation_id is not None and conversation_id not in self.chats:
            raise UnknownConversation(conversation_id)
        cid = conversation_id or str(uuid.uuid4())
        with self._locks[cid]:
            chat = copy.deepcopy(self.chats.get(cid)) or Conversation(cid, thinking)
            yield chat
            chat.history += [m.payload for m in chat.new_messages]
            self._sent += [datetime.now(UTC) for m in chat.new_messages if m.role == "user"]
            self.audit_log[cid] += chat.audit
            chat.new_messages, chat.audit = [], []
            self.chats[cid] = chat


class PostgresStore:
    def __init__(self, url: str) -> None:
        self._url = url

    def ping(self) -> None:
        """Raises if the database doesn't answer (D41)."""
        with psycopg.connect(self._url, connect_timeout=5) as conn:
            conn.execute("select 1")

    def messages_since(self, start: datetime) -> int:
        """How many customer messages were saved since then."""
        with psycopg.connect(self._url, connect_timeout=30) as conn:
            return conn.execute(
                "select count(*) from messages where role = 'user' and created_at >= %s", (start,)
            ).fetchone()[0]

    @contextmanager
    def open(self, conversation_id: str | None, *, thinking: bool = True):
        if conversation_id is not None:
            try:
                uuid.UUID(conversation_id)
            except ValueError:
                raise UnknownConversation(conversation_id) from None
        # One connection, one transaction: commits at the end, rolls back on error.
        with psycopg.connect(self._url, connect_timeout=30, row_factory=dict_row) as conn:
            chat = self._load(conn, conversation_id, thinking)
            yield chat
            self._save(conn, chat)

    def _load(self, conn, conversation_id: str | None, thinking: bool) -> Conversation:
        if conversation_id is None:
            row = conn.execute(
                "insert into conversations (thinking) values (%s) returning id", (thinking,)
            ).fetchone()
            return Conversation(str(row["id"]), thinking)
        # "for update" locks this chat until we commit, so turns can't overlap.
        row = conn.execute(
            "select * from conversations where id = %s for update", (conversation_id,)
        ).fetchone()
        if row is None:
            raise UnknownConversation(conversation_id)
        history = conn.execute(
            "select payload from messages where conversation_id = %s order by id", (conversation_id,)
        ).fetchall()
        return Conversation(
            id=conversation_id,
            thinking=row["thinking"],
            user_id=row["user_id"],
            failed_verifications=row["failed_verifications"],
            escalated=row["escalated"],
            retrieved_docs=row["retrieved_docs"],
            bank_actions=row["bank_actions"],
            pending=row["pending"],
            history=[m["payload"] for m in history],
        )

    def _save(self, conn, chat: Conversation) -> None:
        conn.execute(
            "update conversations set user_id = %s, failed_verifications = %s, escalated = %s,"
            " retrieved_docs = %s, bank_actions = %s, pending = %s where id = %s",
            (chat.user_id, chat.failed_verifications, chat.escalated, Jsonb(chat.retrieved_docs),
             Jsonb(chat.bank_actions), Jsonb(chat.pending) if chat.pending else None, chat.id),
        )
        for m in chat.new_messages:
            conn.execute(
                "insert into messages (conversation_id, role, content, payload, citations, model,"
                " thinking, prompt_tokens, completion_tokens, latency_s)"
                " values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (chat.id, m.role, m.content, Jsonb(m.payload), Jsonb(list(m.citations)), m.model,
                 m.thinking, m.prompt_tokens, m.completion_tokens, m.latency_s),
            )
        for a in chat.audit:
            conn.execute(
                "insert into audit_log (conversation_id, tool, details, policies, outcome)"
                " values (%s, %s, %s, %s, %s)",
                (chat.id, a.tool, Jsonb(a.details), Jsonb(a.policies), a.outcome),
            )
