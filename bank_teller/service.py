"""One customer turn in, one reply out, with the chat saved (D38)."""

import logging
import time

from bank_teller.agent import Agent, AgentReply
from bank_teller.llm import default_thinking

log = logging.getLogger(__name__)


def handle_message(store, conversation_id: str | None, text: str | None, *,
                   response: dict | None = None, on_event=None) -> tuple[str, AgentReply]:
    """Takes either a typed message or the answer to a card.

    Returns the chat id (new if none was given) and the agent's reply.
    """
    start = time.perf_counter()
    with store.open(conversation_id, thinking=default_thinking()) as chat:
        agent = Agent.restore(chat)
        agent.on_event = on_event
        reply = agent.answer_card(response) if response else agent.respond(text)
        agent.save_to(chat)
    log_turn(chat.id, agent, reply, time.perf_counter() - start)
    return chat.id, reply


def log_turn(conversation_id: str, agent: Agent, reply: AgentReply, seconds: float) -> None:
    """One line per customer turn: what happened, how long it took, what it cost."""
    outcome = ("unavailable" if agent.failure else "handoff" if reply.escalated
               else "card" if reply.components else "answer")
    # The first word only: the rest of a handoff reason is the model's own text.
    reason = (agent.failure or agent.handoff_reason).split(" ")
    fields = {"event": "turn", "conversation_id": conversation_id, "outcome": outcome,
              "reason": " ".join(reason[:2] if reason[0] == "model_error:" else reason[:1]),
              "seconds": round(seconds, 2), **agent.stats,
              "model_seconds": round(agent.stats["model_seconds"], 2),
              "cost_usd": round(agent.stats["cost_usd"], 6)}
    log.info("turn %s", outcome, extra={"fields": fields})
