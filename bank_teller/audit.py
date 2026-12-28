"""What the audit log records about one tool call (D34, D35, D38).

Only approved fields are kept. Anything not listed here is never saved, so a
new tool records nothing about its arguments until someone adds it.
"""

import json
import re
from dataclasses import dataclass, field

from bank_teller.redact import redact

IDENTITY_FIELDS = ("date_of_birth", "email", "phone_number", "address")

_USER_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")  # no "@" or spaces: never an email or address
_DOCUMENT_ID = re.compile(r"^\[(doc_[^\]]+)\]", re.MULTILINE)


@dataclass(frozen=True)
class AuditEntry:
    tool: str
    outcome: str  # ok, refused or error
    details: dict = field(default_factory=dict)
    policies: list[str] = field(default_factory=list)  # ids a search returned


def outcome_of(result: str) -> str:
    if result.startswith(("Refused", "Verification failed")):
        return "refused"
    return "error" if result.startswith("Error") else "ok"


def audit_entry(tool: str, arguments: str, result: str) -> AuditEntry:
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        args = {}
    if not isinstance(args, dict):
        args = {}

    details: dict = {}
    user_id = args.get("user_id")
    if isinstance(user_id, str) and _USER_ID.fullmatch(user_id):
        details["user_id"] = user_id
    for key in ("account_id", "credit_card_account_id", "card_id", "transaction_id"):
        value = args.get(key)
        if isinstance(value, str) and _USER_ID.fullmatch(value):
            details[key] = value
    if tool == "log_verification":
        # Which details were checked, never their values.
        details["fields_checked"] = [f for f in IDENTITY_FIELDS if args.get(f)]
    if tool == "search_policies" and isinstance(args.get("query"), str):
        details["query"] = redact(args["query"])

    policies = _DOCUMENT_ID.findall(result) if tool == "search_policies" else []
    return AuditEntry(tool[:80], outcome_of(result), details, policies)
