"""Saving and restoring chats, with a fake model and the in-memory store."""

import json
from dataclasses import asdict

import pytest

from bank_teller import agent as agent_module
from bank_teller.audit import audit_entry
from bank_teller.llm import Reply, ToolCall
from bank_teller.service import handle_message
from bank_teller.store import MemoryStore, UnknownConversation


def fake_model(monkeypatch, *replies):
    queue = list(replies)
    seen = []

    def fake_chat(messages, **kwargs):
        seen.append((list(messages), kwargs["thinking"]))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(agent_module, "chat", fake_chat)
    return seen


def reply(text="", calls=()):
    return Reply(text, "stop", 10, 5, 0.2, tuple(calls), {"role": "assistant", "content": text})


def test_next_message_sees_history_and_keeps_its_thinking_setting(monkeypatch):
    seen = fake_model(monkeypatch, reply("one"), reply("two"))
    store = MemoryStore()
    monkeypatch.setenv("LLM_THINKING", "off")
    cid, _ = handle_message(store, None, "first")
    monkeypatch.setenv("LLM_THINKING", "on")
    same, answer = handle_message(store, cid, "second")
    assert (same, answer.text) == (cid, "two")
    messages, thinking = seen[1]
    assert [m["content"] for m in messages[1:]] == ["first", "one", "second"]
    assert thinking is False


def test_verification_survives_to_the_next_message(monkeypatch):
    store = MemoryStore()
    bad = ToolCall("1", "log_verification", '{"user_id": "nobody", "email": "a@b.com"}')
    fake_model(monkeypatch, reply(calls=[bad]), reply("sorry"), reply("again"))
    cid, _ = handle_message(store, None, "it's me")
    handle_message(store, cid, "hello")
    assert store.chats[cid].failed_verifications == 1
    assert [a.outcome for a in store.audit_log[cid]] == ["refused"]


def test_a_crash_saves_nothing(monkeypatch):
    store = MemoryStore()
    fake_model(monkeypatch, reply("one"), RuntimeError("boom"))
    cid, _ = handle_message(store, None, "first")
    with pytest.raises(RuntimeError):
        handle_message(store, cid, "second")
    assert [m["content"] for m in store.chats[cid].history] == ["first", "one"]


def test_unknown_chat_is_an_error():
    with pytest.raises(UnknownConversation):
        handle_message(MemoryStore(), "no-such-chat", "hi")


def test_audit_never_holds_identity_values():
    values = {
        "date_of_birth": "01/02/1990", "email": "jane@example.com",
        "phone_number": "555-010-9999", "address": "1 Main Street",
    }
    saved = json.dumps([
        asdict(audit_entry("log_verification", json.dumps({"user_id": "u1", **values}), "Identity verified.")),
        asdict(audit_entry("get_user_information_by_email", '{"email": "jane@example.com"}', "user_id: u1")),
        asdict(audit_entry("some_new_tool", json.dumps(values), "Error: unknown tool")),
        asdict(audit_entry("get_x", '{"user_id": "jane@example.com"}', "Refused: no")),
    ])
    assert not any(v in saved for v in values.values())
    assert "fields_checked" in saved
