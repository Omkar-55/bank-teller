"""The loop, with a fake model: no network and no cost."""

import pytest
from openai import OpenAIError

from bank_teller import agent as agent_module
from bank_teller.agent import UNAVAILABLE_MESSAGE, Agent, cite
from bank_teller.llm import LLMTruncatedError, Reply, ToolCall


def reply(text="", calls=()):
    return Reply(text, "stop", 0, 0, 0, tuple(calls), {"role": "assistant", "content": text})


def fake_model(monkeypatch, *replies):
    """Return each reply in turn; the last one repeats forever."""
    queue = list(replies)

    def fake_chat(messages, **kwargs):
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(agent_module, "chat", fake_chat)


TIME = ToolCall("1", "get_current_time", "{}")


def test_runs_a_tool_then_answers(monkeypatch):
    fake_model(monkeypatch, reply(calls=[TIME]), reply("done"))
    bot = Agent()
    assert bot.respond("hi").text == "done"
    assert [m["role"] for m in bot.messages] == ["system", "user", "assistant", "tool", "assistant"]


def test_step_limit_escalates(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_STEPS", "3")
    fake_model(monkeypatch, reply(calls=[TIME]))
    assert Agent().respond("hi").escalated


def test_transfer_tool_escalates(monkeypatch):
    transfer = ToolCall("1", "transfer_to_human_agents", '{"summary": "wants a person"}')
    fake_model(monkeypatch, reply(calls=[transfer]))
    bot = Agent()
    assert bot.respond("human please").escalated
    assert bot.respond("hello?").escalated


@pytest.mark.parametrize("bad", [LLMTruncatedError("cut off"), reply("")])
def test_failure_or_empty_answer_escalates(monkeypatch, bad):
    fake_model(monkeypatch, bad)
    assert Agent().respond("hi").escalated


def test_outage_is_not_a_handoff_and_the_chat_can_continue(monkeypatch):
    fake_model(monkeypatch, OpenAIError("402 insufficient balance"), reply("Deposits post 6-9 AM."))
    bot = Agent()
    first = bot.respond("Where is my pay?")
    assert first.text == UNAVAILABLE_MESSAGE and not first.escalated
    assert bot.failure.startswith("model_error")
    assert bot.respond("Where is my pay?").text == "Deposits post 6-9 AM."


def test_citations_keep_only_real_customer_facing_documents():
    retrieved = {"doc_a": "Card fees", "doc_b": "Internal: Closing a card"}
    text, sources = cite("No fee [doc_a]. Verify first [doc_b]. Made up [doc_z].", retrieved)
    assert text == "No fee [1]. Verify first. Made up."
    assert sources == ("Card fees",)


def test_thinking_stays_the_same_for_the_whole_chat(monkeypatch):
    seen = []

    def fake_chat(messages, **kwargs):
        seen.append(kwargs["thinking"])
        return reply("ok")

    monkeypatch.setattr(agent_module, "chat", fake_chat)
    monkeypatch.setenv("LLM_THINKING", "off")
    bot = Agent()
    bot.respond("hi")
    monkeypatch.setenv("LLM_THINKING", "on")
    bot.respond("again")
    assert seen == [False, False]
