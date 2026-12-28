"""The agent's bank tools and the identity guard (decisions D17, D18).

The model only asks for tools. This file decides whether they run.
"""

import json
import logging
import os
import re
import uuid
from functools import cache
from pathlib import Path

from openai import OpenAIError
from tau2.domains.banking_knowledge.environment import get_db
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DB_PATH
from tau2.domains.banking_knowledge.tools import KnowledgeTools

from bank_teller import actions
from bank_teller.search import default_search, is_internal

log = logging.getLogger(__name__)

# Anything NOT listed here needs a verified customer (protected by default).
PUBLIC_TOOLS = {
    "search_policies",  # policy text holds no customer data
    "get_user_information_by_email",
    "get_current_time",
    "log_verification",
    "transfer_to_human_agents",
}

# Passed straight to tau2, with tau2's own descriptions.
TAU2_TOOLS = [
    "get_current_time",
    "get_credit_card_accounts_by_user",
    "get_credit_card_transactions_by_user",
    "transfer_to_human_agents",
]

# Read-only tools that tau2 hides until "unlocked". We offer them directly,
# under tau2's names because the policy documents use those names (D51).
ALL_ACCOUNTS = "get_all_user_accounts_by_user_id_3847"
DEBIT_CARDS = "get_debit_cards_by_account_id_7823"
BANK_TRANSACTIONS = "get_bank_account_transactions_9173"
DEBIT_DISPUTES = "get_debit_dispute_status_7483"
# These take an account id, so the guard checks who owns the account.
ACCOUNT_TOOLS = {DEBIT_CARDS, BANK_TRANSACTIONS}
SECRET_CARD_FIELDS = ("cvv",)  # never shown to the model

IDENTITY_FIELDS = ("date_of_birth", "email", "phone_number", "address")
FIELDS_REQUIRED = 2
MAX_FAILED_VERIFICATIONS = 3  # stops guessing a date of birth by trial and error
DEFAULT_SEARCH_TOP_K = 5  # documents per search (D44)


# Benchmark scenarios keep their customers in their own file, not in the main
# database. These are loaded on top of it, so the demo can use them (D52).
# Development scenarios only: held-out ones stay unseen.
DEMO_SCENARIOS = tuple(f"task_{n}" for n in ("036", "038", "054", "082", "084", "085", "088", "089", "092"))


def load_bank():
    """A fresh copy of the bank's data, including the demo scenarios."""
    db = get_db()
    data = db.model_dump()
    for task_id in DEMO_SCENARIOS:
        task = json.loads((Path(KNOWLEDGE_DB_PATH).parent / "tasks" / f"{task_id}.json").read_text())
        start = (task.get("initial_state") or {}).get("initialization_data") or {}
        for table, content in (start.get("agent_data") or {}).items():
            data[table]["data"].update(content.get("data") or {})
    return type(db).model_validate(data)


@cache
def shared_search():
    """Built once and shared: indexing is slow and the documents don't change."""
    return default_search()


def _function(name: str, description: str, properties: list[str], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"} for p in properties},
                "required": required,
            },
        },
    }


# Our own versions: they differ from tau2's so the model never sees the record.
OWN_SCHEMAS = [
    _function(
        "search_policies",
        "Search the bank's policy documents. Ask one topic per search; search again for another.",
        ["query"],
        ["query"],
    ),
    _function(
        "get_user_information_by_email",
        "Find a customer's user_id from their email address.",
        ["email"],
        ["email"],
    ),
    _function(
        "log_verification",
        "Verify the customer's identity. Pass only details the customer told you; "
        f"at least {FIELDS_REQUIRED} must match. date_of_birth is MM/DD/YYYY.",
        ["user_id", *IDENTITY_FIELDS],
        ["user_id"],
    ),
    _function(
        ALL_ACCOUNTS,
        "List the verified customer's checking, savings and credit card accounts with balances.",
        ["user_id"],
        ["user_id"],
    ),
    _function(
        DEBIT_DISPUTES,
        "List the verified customer's debit card disputes. Check this before proposing a new one: each "
        "account has a limit on open disputes.",
        ["user_id"],
        ["user_id"],
    ),
    _function(
        DEBIT_CARDS,
        "List the debit cards on one of the verified customer's checking accounts, with their status.",
        ["account_id"],
        ["account_id"],
    ),
    _function(
        BANK_TRANSACTIONS,
        "List the transactions on one of the verified customer's bank accounts, newest first.",
        ["account_id"],
        ["account_id"],
    ),
]


# Tools that put a card in front of the customer. Each ends the agent's turn (D50).
ASK_CHOICE = "ask_choice"
REQUEST_IDENTITY = "request_identity"
SHOW_CHARGES = "show_charges"
PROPOSE_ACTIONS = "propose_actions"
UI_TOOLS = {ASK_CHOICE, REQUEST_IDENTITY, SHOW_CHARGES, PROPOSE_ACTIONS}

_TEXT = {"type": "string"}
_TEXT_LIST = {"type": "array", "items": _TEXT}


def _ui(name: str, description: str, extra: dict) -> dict:
    # Two separate required fields, so a card can't replace the answer with a bare question.
    properties = {
        "answer": {**_TEXT, "description": "What the policies you found say about their situation, with "
                   "citations: conditions, deadlines, limits and urgent steps to protect them. Empty "
                   "only if no policy applies or you already told them."},
        "question": {**_TEXT, "description": "The one line that leads into the card."},
        **extra,
    }
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(properties)},
    }}


UI_SCHEMAS = [
    _ui(ASK_CHOICE, "Ask a question with 2 to 4 short buttons, for yes/no or a short list. Never to ask permission "
        "for a change: use propose_actions for that.",
        {"options": _TEXT_LIST}),
    _ui(REQUEST_IDENTITY, "Show the form for email, date of birth and phone. Use it to verify a customer.", {}),
    _ui(SHOW_CHARGES, "Show the verified customer some of their transactions so they can mark each "
        "one Mine or Not mine.", {"transaction_ids": _TEXT_LIST}),
    _ui(PROPOSE_ACTIONS, "Show actions for the customer to approve. This is the ONLY way to change anything. "
        "List them in the order they must run. The card has its own checkbox for a dispute's written "
        "statement, so never ask about that separately. Cards are sent by standard delivery to the address "
        "on file; you cannot change the address or speed it up, so never say you will. Allowed actions and the arguments you supply "
        "(names, address, amounts of disputes and fees are filled in for you):\n" + actions.guide(),
        {"actions": {"type": "array", "items": {"type": "object", "properties": {
            "tool": {**_TEXT, "enum": list(actions.ACTIONS)}, "arguments": {"type": "object"}},
            "required": ["tool", "arguments"]}}}),
]


def _normalise(field: str, value: str) -> str:
    if field == "phone_number":
        return re.sub(r"\D", "", value)
    if field == "address":
        return " ".join(re.sub(r"[^\w\s]", " ", value.lower()).split())
    return value.strip().lower()


class ToolSession:
    """Tools for ONE conversation. Holds who has been verified."""

    def __init__(self, search=None) -> None:
        self._search = search
        self.retrieved: dict[str, str] = {}  # doc id -> title, for checking citations
        self._db = load_bank()  # a fresh copy, so conversations don't share changes
        self._tau2 = KnowledgeTools(self._db)
        self.verified_user_id: str | None = None
        self.failed_verifications = 0
        self.bank_actions: list[dict] = []  # approved changes, saved with the chat (option A)
        self.pending: dict | None = None  # the card waiting for an answer

    def replay(self, done: list[dict]) -> None:
        """Re-apply this chat's earlier changes to its fresh copy of the bank."""
        for action in done:
            result = self._tau2.use_tool(action["tool"], **action["args"])
            if result.startswith("Error"):
                log.error("could not replay %s", action["tool"])
        self.bank_actions = list(done)

    def show(self, name: str, arguments: str) -> str:
        """Build the card a UI tool asked for. Returns "" or why it was refused."""
        try:
            args = json.loads(arguments or "{}")
            question = str(args["question"]).strip()
            if not question:
                raise ValueError("question is empty")
            message = "\n\n".join(filter(None, [str(args["answer"]).strip(), question]))
            card = {"id": uuid.uuid4().hex[:12]}
            stored: list[dict] = []
            if name == ASK_CHOICE:
                options = [str(o)[:80] for o in args["options"]][:4]
                if len(options) < 2:
                    raise ValueError("give at least 2 options")
                card.update(type="choices", options=options)
            elif name == REQUEST_IDENTITY:
                if self.verified_user_id:
                    return "Error: the customer is already verified."
                card.update(type="identity")
            else:
                if not self.verified_user_id:
                    return "Refused: verify the customer's identity first."
                if name == SHOW_CHARGES:
                    charges = [actions.transaction(self._db, str(i), self.verified_user_id)
                               for i in args["transaction_ids"]]
                    if not charges:
                        raise ValueError("no transactions given")
                    card.update(type="charges", charges=[
                        {**{k: c[k] for k in ("id", "name", "date", "amount")},
                         "account": actions.account_name(self._db, c["account_id"])} for c in charges])
                else:
                    stored = self._check_actions(args["actions"])
                    card.update(type="actions", actions=[
                        {"title": a["title"], "detail": a["detail"]} for a in stored],
                        needs_statement=any(a["tool"] == actions.DISPUTE_DEBIT for a in stored))
        except actions.Rejected as err:
            return f"Refused: {err}"
        except (ValueError, TypeError, KeyError) as err:
            return f"Error: invalid arguments for {name}: {err}"
        self.pending = {"message": message, "card": card,
                        "actions": [{"tool": a["tool"], "args": a["args"], "title": a["title"]} for a in stored]}
        return ""

    def _check_actions(self, proposed: list) -> list[dict]:
        if not proposed:
            raise ValueError("no actions given")
        trial = self._db.model_copy(deep=True)  # tried here first, so the card can't promise a failure
        bank = KnowledgeTools(trial)
        ready = []
        for item in proposed:
            action = actions.prepare(trial, self.verified_user_id, item["tool"], item.get("arguments", {}))
            result = bank.use_tool(action["tool"], **action["args"])
            if result.startswith("Error"):
                raise actions.Rejected(f"{action['tool']} would fail: {result}")
            ready.append(action)
        return ready

    def run_approved(self, stored: list[dict], statement: bool) -> list[dict]:
        """Carry out exactly what was on the approved card. Stops at the first failure."""
        outcomes = []
        for action in stored:
            args = dict(action["args"])
            if action["tool"] == actions.DISPUTE_DEBIT:
                args["written_statement_provided"] = statement
            result = self._tau2.use_tool(action["tool"], **args)
            ok = not result.startswith("Error")
            outcomes.append({"tool": action["tool"], "args": args, "title": action["title"], "ok": ok,
                             "reference": actions.reference(result) if ok else "", "result": result})
            if not ok:
                break
            self.bank_actions.append({"tool": action["tool"], "args": args})
        return outcomes

    def schemas(self) -> list[dict]:
        """Tool descriptions to send to the model."""
        tau2_schemas = [t.openai_schema for t in self._tau2.get_tools(include=TAU2_TOOLS).values()]
        return OWN_SCHEMAS + UI_SCHEMAS + tau2_schemas

    def execute(self, name: str, arguments: str) -> str:
        """Run a tool the model asked for and return the result as text.

        Refusals and bad input come back as text, so the model can react.
        """
        known = {s["function"]["name"] for s in self.schemas()}
        if name not in known:
            return f"Error: unknown tool {name!r}."
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
                raise ValueError("arguments must be a JSON object with text values")

            if name in ACCOUNT_TOOLS and "account_id" not in args:
                raise ValueError("account_id is required")

            if name not in PUBLIC_TOOLS:
                refusal = self._guard(args)
                if refusal:
                    return refusal

            if name == "search_policies":
                return self._search_policies(**args)
            if name == "get_user_information_by_email":
                return self._find_user_id(**args)
            if name == "log_verification":
                return self._verify(**args)
            if name == DEBIT_CARDS:
                return self._debit_cards(**args)
            return self._tau2.use_tool(name, **args)
        except (ValueError, TypeError) as err:  # bad JSON or wrong parameters
            return f"Error: invalid arguments for {name}: {err}"

    def _search_policies(self, query: str) -> str:
        try:
            search = self._search or shared_search()
            top_k = int(os.environ.get("SEARCH_TOP_K", DEFAULT_SEARCH_TOP_K))
            documents = search.search(query, top_k)
        except (OpenAIError, RuntimeError, FileNotFoundError):
            log.exception("policy search failed")
            return "Error: policy search is unavailable. Do not guess; transfer to a human if needed."
        self.retrieved.update({d.id: d.title for d in documents})
        if not documents:
            return "No matching policy documents."
        results = "\n\n".join(
            f"[{d.id}] {d.title}\n"
            + ("(AGENT ONLY: tell the customer the facts that answer them, such as times, limits and fees. "
              "Do not mention this document or your internal steps.)\n" if is_internal(d.title) else "")
            + d.content
            for d in documents
        )
        return f"{results}\n\nIn your answer, cite the id in square brackets after each fact you take from these."

    def _guard(self, args: dict) -> str | None:
        if self.verified_user_id is None:
            return "Refused: verify the customer's identity first (log_verification)."
        owner = args.get("user_id")
        if "account_id" in args:
            # An unknown account and someone else's get the same answer.
            owner = self._db.accounts.data.get(args["account_id"], {}).get("user_id")
            if args.get("user_id", owner) != owner:
                owner = None
        if owner != self.verified_user_id:
            return "Refused: you may only access the verified customer's own records."
        return None

    def _debit_cards(self, account_id: str) -> str:
        result = self._tau2.use_tool(DEBIT_CARDS, account_id=account_id)
        if not result.startswith("["):  # a message such as "No debit cards found"
            return result
        cards = json.loads(result)
        for card in cards:
            for name in SECRET_CARD_FIELDS:
                card.pop(name, None)
        return json.dumps(cards, indent=2)

    def _find_user_id(self, email: str) -> str:
        wanted = _normalise("email", email)
        for record in self._db.users.data.values():
            if _normalise("email", record["email"]) == wanted:
                return f"user_id: {record['user_id']}"
        return "No customer found with that email."

    def _verify(self, user_id: str, **claims: str) -> str:
        if self.failed_verifications >= MAX_FAILED_VERIFICATIONS:
            return "Refused: too many failed attempts. Transfer to a human agent."
        unknown = set(claims) - set(IDENTITY_FIELDS)
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")

        record = self._db.users.data.get(user_id)
        matches = sum(
            1
            for field, value in claims.items()
            if record and _normalise(field, value) and _normalise(field, value) == _normalise(field, record[field])
        )
        if matches < FIELDS_REQUIRED:
            self.failed_verifications += 1
            # Deliberately does not say which field was wrong.
            return f"Verification failed: {FIELDS_REQUIRED} matching details are needed."

        self.verified_user_id = user_id
        # tau2 keeps the audit record. It returns "failed" if one already exists.
        self._tau2.use_tool(
            "log_verification",
            name=record["name"],
            user_id=user_id,
            time_verified=self._tau2.use_tool("get_current_time").removeprefix("The current time is ").rstrip("."),
            **{f: record[f] for f in IDENTITY_FIELDS},
        )
        return "Identity verified."
