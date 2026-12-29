"""The agent loop: ask the model, run what it asks for, repeat (D14, D21).

Chat with it: uv run --env-file .env python -m bank_teller.agent
"""

import json
import logging
import os
import re
from dataclasses import dataclass, replace

from openai import OpenAIError

from bank_teller.audit import AuditEntry, audit_entry
from bank_teller.logs import cost_usd
from bank_teller.llm import LLMError, LLMTruncatedError, chat, default_thinking
from bank_teller.search import is_internal
from bank_teller.store import Conversation, Message
from bank_teller.tools import UI_TOOLS, ToolSession

log = logging.getLogger(__name__)

DEFAULT_MAX_STEPS = 10  # model calls per customer message (D21)
WRAP_UP_STEPS = 3  # warn the model this many calls before the limit
WRAP_UP = "\n\n(APP NOTE: you are nearly out of steps. Stop searching and answer now with what you have.)"

HANDOFF_MESSAGE = (
    "I'm passing you to a member of our team who will take over from here. "
    "Please stay in the chat."
)
# The model can't be reached. Nobody is taking over, so don't say so.
UNAVAILABLE_MESSAGE = (
    "Sorry, I can't answer right now because of a technical problem on our side. "
    "Please try again in a few minutes."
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
    "You change things only by calling propose_actions: the customer approves the card and the "
    "app carries it out. The card is how you ask permission: never ask 'shall I?' in text or with "
    "ask_choice first, call propose_actions straight away. Never say something was done unless an app event reports it. When policy "
    "calls for an action you can propose, propose all the required steps together. "
    "When the customer asks for several things, check the policies for whether one blocks "
    "another (a dispute or a pending replacement card can block a limit request) before "
    "proposing anything, and put the step that would be blocked first. "
    "A card never replaces an answer: first say what the policies tell the customer (general "
    "facts need no verification), including urgent steps to protect them, and only then ask. "
    "Verify only when you need their own records. You cannot apply for cards or loans, so "
    "never offer to. "
    "Use request_identity to verify someone, show_charges when the customer must say which "
    "transactions are theirs, and ask_choice for yes/no questions. "
    "For a verified customer you can look up their accounts, balances, debit cards and "
    "transactions. For anything you cannot do (giving credits, approving a credit limit, "
    "security investigations), say how the customer can do it if a policy says how, or offer "
    "to transfer them to a person. "
    "Offer a transfer whenever the customer needs more than a policy allows or mentions an "
    "offer or promise you cannot confirm in the policies: when the answer to what they want is "
    "no, or you cannot confirm it, end by asking whether to connect them to a person. Offer that "
    "transfer yourself, even if a document also gives a phone number. "
    "When asked which option gives the most, lead with the best rate on all purchases, then mention "
    "higher rates that apply only to some categories. "
    "Give exact times, amounts and limits from the documents, not vague wording. "
    "State every condition and cost that changes the answer. If something depends on another "
    "product or subscription, search for its price and terms too. "
    "The first time a customer asks for a person about something you can help with, do not "
    "transfer yet: say you can help, start on it in the same reply, and say you will connect "
    "them if they still want a person. When they ask a second time, transfer straight away. "
    "If you cannot resolve the request with your tools, transfer to a human. "
    "A transfer ends the chat, so first finish everything else the customer raised. When the "
    "policy says a card cannot be unlocked in this chat (including when it needs a supervisor "
    "review first), do not just hand it over: offer the options that policy lists, including "
    "closing and replacing the card, and let the customer choose. "
    "When a card is safe to unlock but you cannot unlock it or reset its PIN yourself, say a "
    "person has to do that; never offer to close it for that reason."
)


@dataclass(frozen=True)
class AgentReply:
    text: str
    escalated: bool = False
    sources: tuple[str, ...] = ()  # titles of the cited documents, in citation order
    components: tuple[dict, ...] = ()  # cards to draw under the text (D50)


STATUS = {
    "search_policies": "Checking our policies",
    "get_user_information_by_email": "Finding you",
    "log_verification": "Confirming your identity",
    "get_all_user_accounts_by_user_id_3847": "Finding your accounts",
    "get_debit_cards_by_account_id_7823": "Checking your cards",
    "get_debit_dispute_status_7483": "Checking your disputes",
    "get_bank_account_transactions_9173": "Reading recent activity",
    "get_credit_card_transactions_by_user": "Reading recent activity",
    "propose_actions": "Preparing your options",
}


class StaleCard(Exception):
    """The answer is for a card that is no longer waiting."""


def cite(text: str, retrieved: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    """Take the [doc_id] markers out of the text and collect their titles.

    The customer reads clean text; the page lists the titles beside it. Which document
    backed which sentence stays in the saved model message and in the log (D69).
    Made-up documents and internal procedures are never listed.
    """
    cited: dict[str, str] = {}

    def remove(match: re.Match) -> str:
        for doc_id in (part.strip() for part in match.group(1).split(",")):
            title = retrieved.get(doc_id)
            if title is None:
                log.warning("answer cited a document that was not retrieved")
            elif not is_internal(title):
                cited[doc_id] = title
        return ""

    text = re.sub(r"[ \t]*\[(doc_[^\]]+)\]", remove, text)
    if cited:
        log.info("cited docs=%s", ",".join(cited))
    return text, tuple(cited.values())


class Agent:
    """One conversation with one customer."""

    def __init__(self, session: ToolSession | None = None, thinking: bool | None = None) -> None:
        # Fixed for the whole chat: switching midway may be rejected (D37).
        self.thinking = default_thinking() if thinking is None else thinking
        self.session = session or ToolSession()
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.escalated = False
        self.failure = ""  # why the model could not answer, for logs and evals
        self.handoff_reason = ""  # why this run handed over, for logs and evals
        self.on_event = None  # set to receive progress while streaming: (kind, value)
        # Counts for the log line about this turn.
        self.stats = {"model_calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                      "model_seconds": 0.0, "cost_usd": 0.0, "tools": [], "refused": 0}
        # What this run added, for saving.
        self.new_messages: list[Message] = []
        self.audit: list[AuditEntry] = []

    @classmethod
    def restore(cls, saved: Conversation, session: ToolSession | None = None) -> "Agent":
        """Rebuild the agent for a saved chat."""
        agent = cls(session, thinking=saved.thinking)
        agent.messages += saved.history
        agent.escalated = saved.escalated
        agent.session.verified_user_id = saved.user_id
        agent.session.failed_verifications = saved.failed_verifications
        agent.session.retrieved.update(saved.retrieved_docs)
        agent.session.replay(saved.bank_actions)
        agent.session.pending = saved.pending
        return agent

    def save_to(self, saved: Conversation) -> None:
        saved.escalated = self.escalated
        saved.user_id = self.session.verified_user_id
        saved.failed_verifications = self.session.failed_verifications
        saved.retrieved_docs = dict(self.session.retrieved)
        saved.bank_actions = list(self.session.bank_actions)
        saved.pending = self.session.pending
        saved.new_messages += self.new_messages
        saved.audit += self.audit
        self.new_messages, self.audit = [], []

    def _add(self, payload: dict, content: str = "", **details) -> None:
        """Keep a message for the model (messages) and for saving (new_messages)."""
        self.messages.append(payload)
        self.new_messages.append(Message(payload, content, **details))

    def respond(self, customer_message: str) -> AgentReply:
        """Answer one customer message. Always returns something to show them."""
        self.session.pending = None  # typing instead of answering drops the card
        return self._turn(customer_message, customer_message)

    def answer_card(self, response: dict) -> AgentReply:
        """Handle the customer's answer to the card on screen."""
        pending = self.session.pending
        if not pending or response.get("component_id") != pending["card"]["id"]:
            raise StaleCard
        card, receipt = pending["card"], None
        if card["type"] == "choices":
            choice = response.get("choice")
            if choice not in card["options"]:
                raise StaleCard
            shown = sent = choice
        elif card["type"] == "identity":
            fields = response.get("identity") or {}
            sent = "My details: " + ", ".join(
                f"{name.replace('_', ' ')} {str(fields[name])[:80]}"
                for name in ("email", "date_of_birth", "phone_number") if fields.get(name))
            shown = "Sent my details"
        elif card["type"] == "charges":
            marks = response.get("charges") or {}
            if any(marks.get(c["id"]) not in ("mine", "not_mine") for c in card["charges"]):
                raise StaleCard
            lines = [f"{'Mine' if marks[c['id']] == 'mine' else 'NOT mine'}: {c['name']} {c['amount']} "
                     f"on {c['date']} (transaction {c['id']})" for c in card["charges"]]
            have = "yes" if response.get("card_in_possession") else "no"
            safe = "yes" if response.get("pin_safe") else "no or not sure"
            sent = "\n".join([*lines, f"I still have the card: {have}", f"Nobody else knows my PIN: {safe}"])
            shown = "Sent my answers"
        elif not response.get("approved"):
            sent = shown = "Not yet. Please don't do that."
        else:
            outcomes = self.session.run_approved(pending["actions"], bool(response.get("statement")))
            for o in outcomes:
                self.audit.append(audit_entry(o["tool"], json.dumps(o["args"]), o["result"]))
            receipt = {"id": card["id"], "type": "receipt", "items": [
                {k: o[k] for k in ("title", "ok", "reference")} for o in outcomes]}
            not_run = len(pending["actions"]) - len(outcomes)
            sent = "APP EVENT: the customer approved. Results:\n" + "\n".join(
                f"- {o['title']}: {'done' if o['ok'] else 'FAILED: ' + o['result']}" for o in outcomes)
            if not_run:
                sent += f"\n{not_run} later action(s) were not run."
            shown = "Approved"
        self.session.pending = None
        reply = self._turn(sent, shown)
        return replace(reply, components=(receipt, *reply.components)) if receipt else reply

    def _turn(self, sent: str, shown: str) -> AgentReply:
        """sent is what the model reads; shown is what a person would see in the chat."""
        self._add({"role": "user", "content": sent}, shown)
        if self.escalated:
            return self._escalate()
        max_steps = int(os.environ.get("AGENT_MAX_STEPS", DEFAULT_MAX_STEPS))
        tools = self.session.schemas()

        for step in range(1, max_steps + 1):
            try:
                stream = {"on_delta": lambda text: self.on_event("delta", text)} if self.on_event else {}
                try:
                    reply = chat(self.messages, tools=tools, thinking=self.thinking, **stream)
                except LLMTruncatedError:
                    # Thinking used up the whole cap. Try once more without it (D62).
                    log.warning("reply was cut off; retrying without thinking")
                    if self.on_event:
                        self.on_event("reset", "")
                    reply = chat(self.messages, tools=tools, thinking=False, **stream)
            except OpenAIError as err:  # provider down, no balance, bad key
                log.exception("model unavailable")
                return self._unavailable(f"model_error: {type(err).__name__}")
            except LLMError as err:
                log.exception("model call failed; escalating")
                return self._escalate(f"model_error: {type(err).__name__}")
            self._count(reply)
            answer = None
            if not reply.tool_calls and reply.text.strip():
                text, sources = cite(reply.text, self.session.retrieved)
                answer = AgentReply(text, sources=sources)
            self._add(
                reply.message,
                answer.text if answer else reply.text,
                citations=answer.sources if answer else (),
                model=reply.model,
                thinking=reply.thinking,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                latency_s=reply.latency_s,
            )
            if answer:
                return answer
            if not reply.tool_calls:
                log.warning("empty answer from the model; escalating")
                return self._escalate("empty_answer")

            transferred = False
            if self.on_event and reply.text:
                self.on_event("reset", "")  # text before a tool call isn't the answer
            for call in reply.tool_calls:
                if self.on_event and call.name in STATUS:
                    self.on_event("status", STATUS[call.name])
                if call.name in UI_TOOLS:
                    refusal = "Error: only one card at a time." if self.session.pending else \
                        self.session.show(call.name, call.arguments)
                    result = refusal or "Shown to the customer. Wait for their answer."
                else:
                    result = self.session.execute(call.name, call.arguments)
                # Names and outcomes only: arguments and results hold personal data.
                refused = result.startswith(("Refused", "Error"))
                self.stats["tools"].append(call.name)
                self.stats["refused"] += refused
                log.info("step=%d tool=%s refused=%s", step, call.name, refused)
                self.audit.append(audit_entry(call.name, call.arguments, result))
                if step == max_steps - WRAP_UP_STEPS and call is reply.tool_calls[-1]:
                    result += WRAP_UP  # better a full answer now than a handoff with none
                self._add({"role": "tool", "tool_call_id": call.id, "content": result}, result)
                if call.name == "transfer_to_human_agents" and result.startswith("Transfer successful"):
                    transferred = True
                    asked = call.arguments  # the model's own words; not written to the log
            if transferred:
                return self._escalate("transfer", asked)
            if self.session.pending:  # a card is on screen: the turn is over
                text, sources = cite(self.session.pending["message"], self.session.retrieved)
                self._add({"role": "assistant", "content": text}, text, citations=sources)
                return AgentReply(text, sources=sources, components=(self.session.pending["card"],))

        log.warning("step limit %d reached; escalating", max_steps)
        return self._escalate("step_limit")

    def _count(self, reply) -> None:
        stats = self.stats
        stats["model_calls"] += 1
        stats["prompt_tokens"] += reply.prompt_tokens
        stats["cached_tokens"] += reply.cached_tokens
        stats["completion_tokens"] += reply.completion_tokens
        stats["model_seconds"] += reply.latency_s
        stats["cost_usd"] += cost_usd(reply.model, reply.prompt_tokens, reply.cached_tokens,
                                      reply.completion_tokens)

    def _unavailable(self, reason: str) -> AgentReply:
        """Say so, and keep the chat open so the customer can try again."""
        self.failure = reason
        if self.on_event:
            self.on_event("reset", "")  # drop any half-streamed text
        self._add({"role": "assistant", "content": UNAVAILABLE_MESSAGE}, UNAVAILABLE_MESSAGE)
        return AgentReply(UNAVAILABLE_MESSAGE)

    def _escalate(self, reason: str = "", detail: str = "") -> AgentReply:
        if reason:
            log.info("handoff reason=%s", reason)
            self.handoff_reason = f"{reason} {detail}".strip()
        self.escalated = True
        self.session.pending = None
        self._add({"role": "assistant", "content": HANDOFF_MESSAGE}, HANDOFF_MESSAGE)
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
