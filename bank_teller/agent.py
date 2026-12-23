"""The agent loop: ask the model, run what it asks for, repeat (D14, D21).

Chat with it: uv run --env-file .env python -m bank_teller.agent
"""

import logging
import os
from dataclasses import dataclass

from openai import OpenAIError

from bank_teller.llm import LLMError, chat
from bank_teller.tools import ToolSession

log = logging.getLogger(__name__)

DEFAULT_MAX_STEPS = 10  # model calls per customer message (D21)

HANDOFF_MESSAGE = (
    "I'm passing you to a member of our team who will take over from here. "
    "Please stay in the chat."
)

SYSTEM_PROMPT = (
    "You are a bank's customer support agent. "
    "Before discussing anything about an account, verify the customer: find them by email, "
    "then check 2 of date of birth, email, phone number and address. "
    "Only state facts that a tool returned. You do not have the bank's policy documents yet, "
    "so never guess a policy, fee or timeline. "
    "If you cannot resolve the request with your tools, or the customer asks for a person, "
    "transfer to a human."
)


@dataclass(frozen=True)
class AgentReply:
    text: str
    escalated: bool = False


class Agent:
    """One conversation with one customer."""

    def __init__(self, session: ToolSession | None = None) -> None:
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
                reply = chat(self.messages, tools=tools)
            except (LLMError, OpenAIError):
                log.exception("model call failed; escalating")
                return self._escalate()
            self.messages.append(reply.message)

            if not reply.tool_calls:
                if not reply.text.strip():
                    log.warning("empty answer from the model; escalating")
                    return self._escalate()
                return AgentReply(reply.text)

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
            print(f"\nteller> {agent.respond(text).text}")


if __name__ == "__main__":
    main()
