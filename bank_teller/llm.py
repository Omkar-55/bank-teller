"""Provider-agnostic LLM wrapper (decision D11).

The rest of Bank Teller calls chat() and gets back a Reply. Nothing outside
this file knows which provider or SDK is behind it.
"""

import os
import time
from dataclasses import dataclass
from functools import cache

from openai import OpenAI

# Each provider that speaks the OpenAI format: where it lives, and which
# environment variable holds its key. Adding a provider = adding one line.
PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
    },
}


class LLMError(Exception):
    """Base class for wrapper errors."""


class LLMTruncatedError(LLMError):
    """The model hit max_tokens before finishing (finish_reason == 'length')."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text written by the model: validate before use


@dataclass(frozen=True)
class Reply:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    tool_calls: tuple[ToolCall, ...] = ()
    # The assistant message as sent by the provider. Append it to the
    # conversation before the tool results.
    message: dict | None = None
    # What produced this reply, so it can be saved with the message (D36).
    model: str = ""
    thinking: bool = True


def default_thinking() -> bool:
    """The app-wide setting: LLM_THINKING=on (default) or off."""
    value = os.environ.get("LLM_THINKING", "on").strip().lower()
    if value not in ("on", "off"):
        raise LLMError(f"LLM_THINKING must be 'on' or 'off', not {value!r}")
    return value == "on"


@cache
def _client() -> OpenAI:
    """Build the SDK client once, from environment variables."""
    provider = os.environ.get("LLM_PROVIDER", "deepseek")
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER {provider!r}; known: {list(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    return OpenAI(
        api_key=os.environ[cfg["key_env"]],  # KeyError if missing: fail loudly
        base_url=cfg["base_url"],
        timeout=60,
        max_retries=2,
    )


DEFAULT_MAX_TOKENS = 4000  # D12: thinking tokens count against this cap


def chat(
    messages: list[dict],
    *,
    max_tokens: int | None = None,
    json_mode: bool = False,
    tools: list[dict] | None = None,
    model: str | None = None,
    thinking: bool | None = None,
) -> Reply:
    """Send messages to the configured model and return a Reply.

    max_tokens: per-call cap; if None, uses LLM_MAX_TOKENS from the
    environment, else DEFAULT_MAX_TOKENS.
    json_mode: ask the provider to return parseable JSON (the prompt must
    mention JSON). It does not check keys or values; validate those yourself.
    tools: function descriptions the model may ask to call. Nothing is run here.
    thinking: reason before answering; if None, uses LLM_THINKING. Don't change
    it in the middle of a conversation that uses tools (D37).
    Raises LLMTruncatedError if the answer was cut off by max_tokens.
    """
    model = model or os.environ["LLM_MODEL"]  # never hard-coded: model names change
    if max_tokens is None:
        # Environment variables are always strings, so convert to int.
        max_tokens = int(os.environ.get("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))
    if thinking is None:
        thinking = default_thinking()
    # Sent on every call, so what we record is what was asked for.
    extra = {"extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}}}
    if json_mode:
        extra["response_format"] = {"type": "json_object"}
    if tools:
        extra["tools"] = tools
    start = time.perf_counter()
    resp = _client().chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        **extra,
    )
    latency = time.perf_counter() - start

    choice = resp.choices[0]
    reply = Reply(
        text=choice.message.content or "",
        finish_reason=choice.finish_reason,
        prompt_tokens=resp.usage.prompt_tokens,
        completion_tokens=resp.usage.completion_tokens,
        latency_s=round(latency, 2),
        tool_calls=tuple(
            ToolCall(c.id, c.function.name, c.function.arguments)
            for c in choice.message.tool_calls or []
        ),
        message=choice.message.model_dump(exclude_none=True),
        model=model,
        thinking=thinking,
    )
    if reply.finish_reason == "length":
        raise LLMTruncatedError(
            f"Cut off at max_tokens={max_tokens} "
            f"({reply.completion_tokens} tokens used, thinking included)"
        )
    return reply
