import pytest
from fastapi.testclient import TestClient

from bank_teller import agent as agent_module
from bank_teller.api import app, get_store, visitor_limit
from bank_teller.limits import RateLimited, VisitorLimit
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
    visitor_limit.reset()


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
    assert first == {"conversation_id": first["conversation_id"], "reply": "Hello", "sources": [], "escalated": False, "components": []}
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


def test_visitor_is_limited_per_minute(monkeypatch):
    fake_model(monkeypatch, "Hello")
    monkeypatch.setenv("CHAT_PER_MINUTE", "2")
    client = client_with(MemoryStore())
    codes = [client.post("/chat", json={"message": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("trusted, codes", [("1", [200, 200]), ("", [200, 429])])
def test_visitors_behind_a_proxy(monkeypatch, trusted, codes):
    fake_model(monkeypatch, "Hello")
    monkeypatch.setenv("CHAT_PER_MINUTE", "1")
    monkeypatch.setenv("TRUST_PROXY", trusted)
    client = client_with(MemoryStore())
    got = [client.post("/chat", json={"message": "hi"}, headers={"X-Forwarded-For": f"9.9.9.9, {ip}"}).status_code
           for ip in ("1.1.1.1", "2.2.2.2")]
    assert got == codes


def test_one_visitor_is_limited_per_day(monkeypatch):
    monkeypatch.setenv("CHAT_PER_VISITOR_PER_DAY", "2")
    now = [0.0]
    limit = VisitorLimit(clock=lambda: now[0])
    for _ in range(2):
        limit.check("a")
        now[0] += 3600
    with pytest.raises(RateLimited):
        limit.check("a")
    limit.check("b")
    now[0] = 24 * 3600
    limit.check("a")


def test_daily_limit_covers_everyone(monkeypatch):
    fake_model(monkeypatch, "Hello")
    monkeypatch.setenv("CHAT_PER_DAY", "1")
    client = client_with(MemoryStore())
    assert client.post("/chat", json={"message": "hi"}).status_code == 200
    visitor_limit.reset()  # as if someone else were asking
    refused = client.post("/chat", json={"message": "hi"})
    assert refused.status_code == 429
    assert int(refused.headers["Retry-After"]) > 0


def test_visitor_can_return_after_a_minute(monkeypatch):
    monkeypatch.setenv("CHAT_PER_MINUTE", "1")
    now = [0.0]
    limit = VisitorLimit(clock=lambda: now[0])
    limit.check("a")
    with pytest.raises(RateLimited):
        limit.check("a")
    now[0] = 60.0
    limit.check("a")
