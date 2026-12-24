"""The agent's bank tools and the identity guard (decisions D17, D18).

The model only asks for tools. This file decides whether they run.
"""

import json
import logging
import os
import re
from functools import cache

from openai import OpenAIError
from tau2.domains.banking_knowledge.environment import get_db
from tau2.domains.banking_knowledge.tools import KnowledgeTools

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
    "transfer_to_human_agents",
]

IDENTITY_FIELDS = ("date_of_birth", "email", "phone_number", "address")
FIELDS_REQUIRED = 2
MAX_FAILED_VERIFICATIONS = 3  # stops guessing a date of birth by trial and error
DEFAULT_SEARCH_TOP_K = 10  # documents per search (D28)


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
        self._db = get_db()  # a fresh copy, so conversations don't share changes
        self._tau2 = KnowledgeTools(self._db)
        self.verified_user_id: str | None = None
        self.failed_verifications = 0

    def schemas(self) -> list[dict]:
        """Tool descriptions to send to the model."""
        tau2_schemas = [t.openai_schema for t in self._tau2.get_tools(include=TAU2_TOOLS).values()]
        return OWN_SCHEMAS + tau2_schemas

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
        if args.get("user_id") != self.verified_user_id:
            return "Refused: you may only access the verified customer's own records."
        return None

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
