"""One customer turn in, one reply out, with the chat saved (D38)."""

from bank_teller.agent import Agent, AgentReply
from bank_teller.llm import default_thinking


def handle_message(store, conversation_id: str | None, text: str | None, *,
                   response: dict | None = None, on_event=None) -> tuple[str, AgentReply]:
    """Takes either a typed message or the answer to a card.

    Returns the chat id (new if none was given) and the agent's reply.
    """
    with store.open(conversation_id, thinking=default_thinking()) as chat:
        agent = Agent.restore(chat)
        agent.on_event = on_event
        reply = agent.answer_card(response) if response else agent.respond(text)
        agent.save_to(chat)
    return chat.id, reply
