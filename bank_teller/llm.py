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
    cached_tokens: int = 0  # part of prompt_tokens the provider had cached (cheaper)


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


DEFAULT_MAX_TOKENS = 16000  # thinking tokens count against this cap; action plans need room (D53)


def chat(
    messages: list[dict],
    *,
    max_tokens: int | None = None,
    json_mode: bool = False,
    tools: list[dict] | None = None,
    model: str | None = None,
    thinking: bool | None = None,
    on_delta=None,
) -> Reply:
    """Send messages to the configured model and return a Reply.

    max_tokens: per-call cap; if None, uses LLM_MAX_TOKENS from the
    environment, else DEFAULT_MAX_TOKENS.
    json_mode: ask the provider to return parseable JSON (the prompt must
    mention JSON). It does not check keys or values; validate those yourself.
    tools: function descriptions the model may ask to call. Nothing is run here.
    thinking: reason before answering; if None, uses LLM_THINKING. Don't change
    it in the middle of a conversation that uses tools (D37).
    on_delta: if given, the reply is streamed and this is called with each piece of text.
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
    if on_delta:
        return _stream(model, messages, max_tokens, extra, thinking, on_delta, start)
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
        cached_tokens=getattr(resp.usage, "prompt_cache_hit_tokens", 0) or 0,
    )
    return _checked(reply, max_tokens)


def _checked(reply: Reply, max_tokens: int) -> Reply:
    if reply.finish_reason == "length":
        raise LLMTruncatedError(
            f"Cut off at max_tokens={max_tokens} "
            f"({reply.completion_tokens} tokens used, thinking included)"
        )
    return reply


def _stream(model, messages, max_tokens, extra, thinking, on_delta, start) -> Reply:
    """The same request, received in pieces, then put back together."""
    text, reasoning, finish, usage = "", "", "", None
    calls: dict[int, dict] = {}
    stream = _client().chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens,
        stream=True, stream_options={"include_usage": True}, **extra,
    )
    for chunk in stream:
        usage = chunk.usage or usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        finish = choice.finish_reason or finish
        # Thinking is kept for the next request (the provider expects it back), never shown.
        reasoning += getattr(choice.delta, "reasoning_content", None) or ""
        if choice.delta.content:
            text += choice.delta.content
            on_delta(choice.delta.content)
        for part in choice.delta.tool_calls or []:
            call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
            call["id"] = part.id or call["id"]
            if part.function:
                call["name"] += part.function.name or ""
                call["arguments"] += part.function.arguments or ""
    message: dict = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for _, c in sorted(calls.items())]
    return _checked(Reply(
        text=text,
        finish_reason=finish,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        latency_s=round(time.perf_counter() - start, 2),
        tool_calls=tuple(ToolCall(c["id"], c["name"], c["arguments"]) for _, c in sorted(calls.items())),
        message=message,
        model=model,
        thinking=thinking,
        cached_tokens=getattr(usage, "prompt_cache_hit_tokens", 0) or 0,
    ), max_tokens)
