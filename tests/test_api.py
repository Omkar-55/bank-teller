import pytest
from fastapi.testclient import TestClient

from bank_teller import agent as agent_module
from bank_teller.api import app, get_store
from bank_teller.llm import Reply
from bank_teller.store import MemoryStore


class BrokenStore:
    def ping(self):
        raise ConnectionError("password=hunter2 host=db.internal")


def client_with(store):
    app.dependency_overrides[get_store] = lambda: store
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_health_does_not_touch_the_store():
    assert client_with(BrokenStore()).get("/health").json() == {"status": "ok"}


def test_ready_when_the_store_answers():
    response = client_with(MemoryStore()).get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "store": "MemoryStore"}


def test_not_ready_hides_the_error():
    response = client_with(BrokenStore()).get("/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "not ready"}


def fake_model(monkeypatch, text):
    message = {"role": "assistant", "content": text}
    monkeypatch.setattr(agent_module, "chat", lambda messages, **kw: Reply(text, "stop", 10, 5, 0.2, (), message))


def test_chat_starts_and_continues_a_conversation(monkeypatch):
    fake_model(monkeypatch, "Hello")
    client = client_with(MemoryStore())
    first = client.post("/chat", json={"message": "hi"}).json()
    assert first == {"conversation_id": first["conversation_id"], "reply": "Hello", "sources": [], "escalated": False}
    second = client.post("/chat", json={"message": "again", "conversation_id": first["conversation_id"]})
    assert second.json()["conversation_id"] == first["conversation_id"]


def test_chat_unknown_conversation():
    response = client_with(MemoryStore()).post("/chat", json={"message": "hi", "conversation_id": "nope"})
    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [{}, {"message": "   "}, {"message": "x" * 2001}, {"message": "hi", "conversationid": "typo"}],
)
def test_chat_rejects_bad_requests(body):
    assert client_with(MemoryStore()).post("/chat", json=body).status_code == 422
