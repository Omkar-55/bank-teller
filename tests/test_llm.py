"""The thinking switch, with a fake provider: no network and no cost."""

from types import SimpleNamespace

import pytest

from bank_teller import llm


@pytest.fixture
def sent(monkeypatch):
    """Capture what chat() would send to the provider."""
    request = {}

    def create(**kwargs):
        request.update(kwargs)
        message = SimpleNamespace(content="ok", tool_calls=None, model_dump=lambda **_: {})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "_client", lambda: client)
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("LLM_THINKING", raising=False)
    return request


@pytest.mark.parametrize(
    "setting, argument, expected",
    [(None, None, True), ("off", None, False), ("off", True, True), ("on", False, False)],
)
def test_call_argument_beats_setting_beats_default(sent, monkeypatch, setting, argument, expected):
    if setting:
        monkeypatch.setenv("LLM_THINKING", setting)
    reply = llm.chat([], thinking=argument)
    assert sent["extra_body"]["thinking"]["type"] == ("enabled" if expected else "disabled")
    assert (reply.thinking, reply.model) == (expected, "test-model")


def test_a_typo_in_the_setting_is_an_error(sent, monkeypatch):
    monkeypatch.setenv("LLM_THINKING", "of")
    with pytest.raises(llm.LLMError):
        llm.chat([])
