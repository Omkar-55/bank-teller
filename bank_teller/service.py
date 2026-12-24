"""One customer message in, one reply out, with the chat saved (D38)."""

from bank_teller.agent import Agent, AgentReply
from bank_teller.llm import default_thinking


def handle_message(store, conversation_id: str | None, text: str) -> tuple[str, AgentReply]:
    """Returns the chat id (new if none was given) and the agent's reply."""
    with store.open(conversation_id, thinking=default_thinking()) as chat:
        agent = Agent.restore(chat)
        reply = agent.respond(text)
        agent.save_to(chat)
    return chat.id, reply
