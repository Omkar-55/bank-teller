"""The agent loop: ask the model, run what it asks for, repeat (D14, D21).

Chat with it: uv run --env-file .env python -m bank_teller.agent
"""

import logging
import os
import re
from dataclasses import dataclass

from openai import OpenAIError

from bank_teller.llm import LLMError, chat, default_thinking
from bank_teller.search import is_internal
from bank_teller.tools import ToolSession

log = logging.getLogger(__name__)

DEFAULT_MAX_STEPS = 10  # model calls per customer message (D21)

HANDOFF_MESSAGE = (
    "I'm passing you to a member of our team who will take over from here. "
    "Please stay in the chat."
)

SYSTEM_PROMPT = (
    "You are a bank's customer support agent. "
    "General questions about how products and policies work need no verification: answer them "
    "from search_policies. "
    "Before looking up or changing anything on the customer's own account, verify them: find them by email, "
    "then check 2 of date of birth, email, phone number and address. "
    "Only state facts that a tool returned. For any policy, fee, limit or timeline, "
    "use search_policies first and never guess. After a statement that comes from a document, "
    "cite it with its id in square brackets, like [doc_example_001]. Cite only the documents "
    "you actually used. Never quote internal procedures, tool names or codes to the customer. "
    "Offer only what your tools can actually do. You cannot file disputes, freeze, block, close "
    "or replace cards, move money or change account details, so never offer to. The only account "
    "information you can look up is which credit cards a verified customer has: you cannot see "
    "transactions, balances of bank accounts or account limits, so never offer to check them. Instead, say how "
    "the customer can do it themselves if a policy says how, or offer to transfer them to a person. "
    "Never write that you can help close, cancel, report, replace or order anything: say that a "
    "person can, and offer the transfer. "
    "Offer a transfer whenever the customer needs more than a policy allows, wants an action you "
    "cannot do, or mentions an offer or promise you cannot confirm in the policies. Offer that transfer yourself, "
    "even if a document also gives a phone number. "
    "When asked which option gives the most, lead with the best rate on all purchases, then mention "
    "higher rates that apply only to some categories. "
    "Give exact times, amounts and limits from the documents, not vague wording. "
    "State every condition and cost that changes the answer. If something depends on another "
    "product or subscription, search for its price and terms too. "
    "If you cannot resolve the request with your tools, or the customer asks for a person, "
    "transfer to a human."
)


@dataclass(frozen=True)
class AgentReply:
    text: str
    escalated: bool = False
    sources: tuple[str, ...] = ()  # titles of the cited documents, in citation order


def cite(text: str, retrieved: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    """Turn [doc_id] markers into [1], [2] and collect their titles.

    Markers for documents that were never retrieved (made up) and for internal
    procedures are removed, so the customer only sees real, shareable sources.
    """
    numbers: dict[str, int] = {}

    def number(match: re.Match) -> str:
        marks = ""
        for doc_id in (part.strip() for part in match.group(1).split(",")):
            title = retrieved.get(doc_id)
            if title is None:
                log.warning("answer cited a document that was not retrieved")
            elif not is_internal(title):
                marks += f"[{numbers.setdefault(doc_id, len(numbers) + 1)}]"
        return f" {marks}" if marks else ""

    text = re.sub(r"[ \t]*\[(doc_[^\]]+)\]", number, text)
    return text, tuple(retrieved[doc_id] for doc_id in numbers)


class Agent:
    """One conversation with one customer."""

    def __init__(self, session: ToolSession | None = None, thinking: bool | None = None) -> None:
        # Fixed for the whole chat: switching midway may be rejected (D37).
        self.thinking = default_thinking() if thinking is None else thinking
        self.session = session or ToolSession()
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.escalated = False

    def respond(self, customer_message: str) -> AgentReply:
        """Answer one customer message. Always returns something to show them."""
        if self.escalated:
            return AgentReply(HANDOFF_MESSAGE, escalated=True)
        self.messages.append({"role": "user", "content": customer_message})
        max_steps = int(os.environ.get("AGENT_MAX_STEPS", DEFAULT_MAX_STEPS))
        tools = self.session.schemas()

        for step in range(1, max_steps + 1):
            try:
                reply = chat(self.messages, tools=tools, thinking=self.thinking)
            except (LLMError, OpenAIError):
                log.exception("model call failed; escalating")
                return self._escalate()
            self.messages.append(reply.message)

            if not reply.tool_calls:
                if not reply.text.strip():
                    log.warning("empty answer from the model; escalating")
                    return self._escalate()
                text, sources = cite(reply.text, self.session.retrieved)
                return AgentReply(text, sources=sources)

            transferred = False
            for call in reply.tool_calls:
                result = self.session.execute(call.name, call.arguments)
                # Names and outcomes only: arguments and results hold personal data.
                log.info(
                    "step=%d tool=%s refused=%s",
                    step, call.name, result.startswith(("Refused", "Error")),
                )
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                if call.name == "transfer_to_human_agents" and result.startswith("Transfer successful"):
                    transferred = True
            if transferred:
                return self._escalate()

        log.warning("step limit %d reached; escalating", max_steps)
        return self._escalate()

    def _escalate(self) -> AgentReply:
        self.escalated = True
        return AgentReply(HANDOFF_MESSAGE, escalated=True)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="  [%(levelname)s] %(message)s")
    log.setLevel(logging.INFO)
    agent = Agent()
    print("Bank Teller. Type your message, or 'quit'.")
    while not agent.escalated:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if text:
            answer = agent.respond(text)
            print(f"\nteller> {answer.text}")
            for n, title in enumerate(answer.sources, start=1):
                print(f"  [{n}] {title}")


if __name__ == "__main__":
    main()
