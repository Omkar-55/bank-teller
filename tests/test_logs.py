"""Logs and the usage report: no network and no cost."""

import json
import logging
from datetime import UTC, datetime

from bank_teller import agent as agent_module
from bank_teller.llm import Reply
from bank_teller.logs import JsonFormatter, cost_usd
from bank_teller.service import handle_message
from bank_teller.store import MemoryStore
from scripts.usage_report import summarize


def test_cost_counts_cached_input_and_peak_hours():
    off_peak = datetime(2026, 12, 29, 12, tzinfo=UTC)
    peak = datetime(2026, 12, 29, 7, tzinfo=UTC)
    assert cost_usd("deepseek-flash", 2_000_000, 1_000_000, 1_000_000, off_peak) == 0.753
    assert cost_usd("deepseek-flash", 2_000_000, 1_000_000, 1_000_000, peak) == 1.506
    assert cost_usd("another-model", 100, 0, 100, peak) == 0


def test_a_turn_logs_one_line_without_the_message(monkeypatch, caplog):
    message = {"role": "assistant", "content": "Hello"}
    monkeypatch.setattr(agent_module, "chat",
                        lambda messages, **kw: Reply("Hello", "stop", 10, 5, 0.2, (), message, "deepseek-flash"))
    with caplog.at_level(logging.INFO, logger="bank_teller"):
        chat_id, _ = handle_message(MemoryStore(), None, "my secret is 4111")
    [record] = [r for r in caplog.records if getattr(r, "fields", {}).get("event") == "turn"]
    line = json.loads(JsonFormatter().format(record))
    assert line["conversation_id"] == chat_id and line["outcome"] == "answer"
    assert line["model_calls"] == 1 and line["prompt_tokens"] == 10 and line["cost_usd"] > 0
    assert "4111" not in json.dumps(line)


def test_report_adds_up_turns_and_errors():
    turn = {"event": "turn", "conversation_id": "a", "outcome": "handoff", "reason": "transfer",
            "seconds": 4, "cost_usd": 0.01, "tools": ["KB_search"]}
    report = summarize([{"jsonPayload": turn}, {"jsonPayload": turn},
                        {"severity": "ERROR", "jsonPayload": {"message": "model unavailable\ntrace"}}])
    assert "chats: 1   turns: 2" in report
    assert "$0.0200" in report and "2  transfer" in report and "1  model unavailable" in report
