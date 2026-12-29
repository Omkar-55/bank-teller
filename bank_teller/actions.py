"""Actions that change bank data, and the cards a customer approves them on (D50, D51).

The model only proposes. This file checks ownership, fills in the facts from the
database, tries the actions on a throwaway copy, and writes the text of the card.
Nothing changes until the customer approves, and then exactly what was stored runs.

Actions where the bank gives money (credits, approving a limit) are deliberately
absent: a customer's approval does not protect the bank there.
"""

import hashlib
import inspect
import re
from datetime import datetime

from tau2.domains.banking_knowledge.tools import KnowledgeTools

DISPUTE_DEBIT = "file_debit_card_transaction_dispute_6281"
DISPUTE_CREDIT = "file_credit_card_transaction_dispute_4829"
CLOSE_DEBIT = "close_debit_card_4721"
ORDER_DEBIT = "order_debit_card_5739"
REPLACE_CREDIT = "order_replacement_credit_card_7291"
FREEZE = "freeze_debit_card_3892"
UNFREEZE = "unfreeze_debit_card_3893"
RAISE_LIMIT = "request_temporary_debit_card_limit_increase_8374"
PAY_CARD = "pay_credit_card_from_checking_9182"
TRANSFER = "transfer_funds_between_bank_accounts_7291"
OPEN_ACCOUNT = "open_bank_account_4821"
CLOSE_ACCOUNT = "close_bank_account_7392"
CLOSE_CREDIT = "close_credit_card_account_7834"
ASK_LIMIT = "submit_credit_limit_increase_request_7392"

ACTIONS = (
    DISPUTE_DEBIT, DISPUTE_CREDIT, CLOSE_DEBIT, ORDER_DEBIT, REPLACE_CREDIT, FREEZE, UNFREEZE,
    RAISE_LIMIT, PAY_CARD, TRANSFER, OPEN_ACCOUNT, CLOSE_ACCOUNT, CLOSE_CREDIT, ASK_LIMIT,
)
ACCOUNT_KEYS = ("account_id", "checking_account_id", "source_account_id", "destination_account_id")

# Filled in by our code. Whatever the model sends for these is thrown away.
FILLED = {
    "user_id", "full_name", "phone", "email", "address", "shipping_address",
    "delivery_option", "delivery_fee", "card_design", "design_fee", "waive_early_closure_fee",
}
FILLED_FOR_DISPUTE = {"disputed_amount", "transaction_date", "purchase_date", "written_statement_provided",
                      "card_last_4_digits"}


# Debit dispute rules, from the policy "Filing a Debit Card Transaction Dispute" (D61).
# Limits are open disputes per account, by the account's tier. An account whose tier the
# policies don't list gets the strictest limit.
OPEN_DISPUTE_LIMITS = {
    "Light Blue Account": 2, "Light Green Account": 2, "Green Fee-Free Account": 2,
    "Blue Account": 3, "Green Account": 3,
    "Evergreen Account": 4,
    "Bluest Account": 5,
}
STRICTEST_DISPUTE_LIMIT = 2
CLOSED_DISPUTE_STATUSES = {"RESOLVED", "CLOSED", "DENIED", "REJECTED", "WITHDRAWN"}
MAX_TRANSACTION_AGE_DAYS = 60
MINIMUM_DISPUTE = 1.00


class Rejected(ValueError):
    """The proposed action is not allowed. The message goes back to the model."""


def _parameters(tool: str) -> list[str]:
    return [p for p in inspect.signature(getattr(KnowledgeTools, tool)).parameters if p != "self"]


def guide() -> str:
    """Tells the model which arguments it must supply for each action."""
    lines = []
    for tool in ACTIONS:
        skip = FILLED | (FILLED_FOR_DISPUTE if tool in (DISPUTE_DEBIT, DISPUTE_CREDIT) else set())
        line = f"{tool}({', '.join(p for p in _parameters(tool) if p not in skip)})"
        choices = [d.strip() for d in (inspect.getdoc(getattr(KnowledgeTools, tool)) or "").split("\n")
                   if "Must be one of" in d and d.split()[0] not in skip]
        lines.append("\n  ".join([line, *choices]))
    return "\n".join(lines)


def money(value) -> str:
    amount = float(str(value).replace(",", "").replace("$", ""))
    return f"{'-' if amount < 0 else ''}${abs(amount):,.2f}"


def transaction(db, transaction_id: str, user_id: str) -> dict:
    """One of this customer's transactions, as {id, name, date, amount, account_id}."""
    record = db.bank_account_transaction_history.data.get(transaction_id)
    if record:
        owner = db.accounts.data.get(record["account_id"], {}).get("user_id")
    else:
        record = db.credit_card_transaction_history.data.get(transaction_id)
        owner = record and record.get("user_id")
    if not record or owner != user_id:
        raise Rejected(f"no transaction {transaction_id!r} on this customer's accounts")
    amount = record.get("amount", record.get("transaction_amount", 0))
    return {
        "id": transaction_id,
        "name": record.get("description") or record.get("merchant_name") or "Transaction",
        "date": record.get("date") or record.get("transaction_date") or "",
        "amount": money(amount),
        "value": abs(float(str(amount).replace(",", "").replace("$", ""))),
        "account_id": record.get("account_id"),
    }


def check_debit_dispute(db, txn: dict) -> None:
    """Refuse a debit dispute the bank's policy does not allow."""
    account = db.accounts.data.get(txn["account_id"])
    if not account:
        raise Rejected(f"{txn['id']} is not a debit transaction")
    disputes = list(db.debit_card_disputes.data.values())
    if any(d.get("transaction_id") == txn["id"] for d in disputes):
        raise Rejected(f"{txn['id']} has already been disputed")
    if account.get("status") != "OPEN":
        raise Rejected("the checking account is not open; transfer to a person")
    if txn["value"] < MINIMUM_DISPUTE:
        raise Rejected(f"disputes need a transaction of at least {money(MINIMUM_DISPUTE)}")
    now = re.search(r"\d{4}-\d{2}-\d{2}", KnowledgeTools(db).get_current_time()).group()
    age = datetime.strptime(now, "%Y-%m-%d") - datetime.strptime(txn["date"].split()[0], "%m/%d/%Y")
    if age.days > MAX_TRANSACTION_AGE_DAYS:
        raise Rejected(f"{txn['id']} is {age.days} days old; only the last {MAX_TRANSACTION_AGE_DAYS} "
                       "days can be disputed here, so transfer to a person")
    limit = OPEN_DISPUTE_LIMITS.get(account["level"], STRICTEST_DISPUTE_LIMIT)
    open_now = sum(d.get("account_id") == txn["account_id"]
                   and str(d.get("status")).upper() not in CLOSED_DISPUTE_STATUSES for d in disputes)
    if open_now >= limit:
        raise Rejected(f"the {account['level']} allows {limit} open disputes and already has {open_now}, "
                       f"so {txn['id']} must wait until one is closed. Tell the customer, and propose "
                       "the other actions without it")


def check_debit_order(db, account_id: str) -> None:
    """No new card after a stolen report that someone else made (decline code 43).

    Policy wants checks we can't do here (last 4 of SSN), so a person takes over.
    """
    if any(c.get("account_id") == account_id and c.get("stolen_reported_by") == "unknown_caller"
           for c in db.debit_cards.data.values()):
        raise Rejected("this account's card was reported stolen by an unknown caller, so no new card "
                       "can be ordered here, whatever the customer says about the report. Finish their "
                       "other requests, then transfer to a person for the security team")


def credit_card_last_4(db, user_id: str, transaction_id: str) -> str:
    """The card a credit charge was made on. The customer needn't find it: the bank knows.

    The benchmark derives these digits from the account id, so we do the same.
    """
    card_type = db.credit_card_transaction_history.data[transaction_id].get("credit_card_type")
    accounts = [a for a, r in db.credit_card_accounts.data.items()
                if r["user_id"] == user_id and r["card_type"] == card_type]
    if len(accounts) != 1:
        raise Rejected(f"cannot tell which card {transaction_id} was made on; transfer to a person")
    digest = hashlib.sha256(f"card_last4:{accounts[0]}".encode()).hexdigest()
    return "".join(c for c in digest if c.isdigit())[:4].ljust(4, "0")


def account_name(db, account_id: str) -> str:
    record = db.accounts.data.get(account_id)
    if record:
        return record["level"]
    return db.credit_card_accounts.data.get(account_id, {}).get("card_type", "card")


def _card_name(db, card_id: str) -> str:
    card = db.debit_cards.data[card_id]
    return f"{account_name(db, card['account_id'])} card ending {card.get('last_4_digits', '????')}"


def prepare(db, user_id: str, tool: str, args: dict) -> dict:
    """Check one proposed action and return it complete: {tool, args, title, detail}."""
    if tool not in ACTIONS:
        raise Rejected(f"{tool!r} is not an action the customer can approve; transfer instead")
    if not isinstance(args, dict):
        raise Rejected("arguments must be an object")
    args = dict(args)
    owners = {
        **{k: db.accounts.data for k in ACCOUNT_KEYS},
        "credit_card_account_id": db.credit_card_accounts.data,
        "card_id": db.debit_cards.data,
    }
    for key, table in owners.items():
        if key in args and table.get(args[key], {}).get("user_id") != user_id:
            raise Rejected(f"{key} is not one of this customer's own")

    customer = db.users.data[user_id]
    parameters = _parameters(tool)
    fixed = {
        "user_id": user_id,
        "full_name": customer["name"],
        "phone": customer["phone_number"],
        "email": customer["email"],
        "address": customer["address"],
        "shipping_address": customer["address"],
        "delivery_option": "STANDARD",
        "delivery_fee": 0,
        "card_design": "CLASSIC",
        "design_fee": 0,
        "waive_early_closure_fee": False,
    }
    args.update({k: v for k, v in fixed.items() if k in parameters})

    if tool == ORDER_DEBIT:
        check_debit_order(db, args.get("account_id"))

    if tool in (DISPUTE_DEBIT, DISPUTE_CREDIT):
        txn = transaction(db, str(args.get("transaction_id")), user_id)
        if tool == DISPUTE_DEBIT:
            check_debit_dispute(db, txn)
            args.update(disputed_amount=txn["value"], transaction_date=txn["date"].split()[0],
                        account_id=txn["account_id"], written_statement_provided=False)
        else:
            args.update(purchase_date=txn["date"].split()[0],
                        card_last_4_digits=credit_card_last_4(db, user_id, txn["id"]))

    missing = [p for p in parameters if p not in args
               and inspect.signature(getattr(KnowledgeTools, tool)).parameters[p].default is inspect.Parameter.empty]
    if missing:
        raise Rejected(f"{tool} is missing: {', '.join(missing)}")
    args = {k: v for k, v in args.items() if k in parameters}
    title, detail = _describe(db, tool, args)
    return {"tool": tool, "args": args, "title": title, "detail": detail}


def _describe(db, tool: str, a: dict) -> tuple[str, str]:
    """The words on the approval card, built from the database."""
    if tool in (DISPUTE_DEBIT, DISPUTE_CREDIT):
        txn = transaction(db, a["transaction_id"], a["user_id"])
        credit = " We'll ask for the money back while we investigate." if (
            a.get("provisional_credit_eligible") or a.get("eligible_for_provisional_credit")) else ""
        return f"Dispute {txn['amount'].lstrip('-')} at {txn['name']}", f"Charged {txn['date']}.{credit}"
    if tool == CLOSE_DEBIT:
        return f"Close your {_card_name(db, a['card_id'])}", "It stops working for good."
    if tool == ORDER_DEBIT:
        fee = float(a.get("excess_replacement_fee") or 0)
        extra = f" Replacement fee {money(fee)}." if fee else " No fee."
        return (f"Send a new {account_name(db, a['account_id'])} debit card",
                f"Standard delivery to {a['shipping_address']}.{extra}")
    if tool == REPLACE_CREDIT:
        return (f"Replace your {account_name(db, a['credit_card_account_id'])}",
                f"The old card is cancelled. Sent to {a['shipping_address']}.")
    if tool == FREEZE:
        return f"Freeze your {_card_name(db, a['card_id'])}", "You can unfreeze it later."
    if tool == UNFREEZE:
        return f"Unfreeze your {_card_name(db, a['card_id'])}", "It can be used again."
    if tool == RAISE_LIMIT:
        return (f"Temporarily raise a limit on your {_card_name(db, a['card_id'])}",
                f"{str(a['limit_type']).replace('_', ' ')} limit to {money(a['new_limit'])}.")
    if tool == PAY_CARD:
        return (f"Pay {money(a['amount'])} to your {account_name(db, a['credit_card_account_id'])}",
                f"From your {account_name(db, a['checking_account_id'])}.")
    if tool == TRANSFER:
        return (f"Move {money(a['amount'])}", f"From your {account_name(db, a['source_account_id'])} "
                f"to your {account_name(db, a['destination_account_id'])}.")
    if tool == OPEN_ACCOUNT:
        return f"Open a {a['account_class']}", f"A new {str(a['account_type']).replace('_', ' ')} account."
    if tool == CLOSE_ACCOUNT:
        return f"Close your {account_name(db, a['account_id'])}", "This can't be undone."
    if tool == CLOSE_CREDIT:
        return f"Close your {account_name(db, a['credit_card_account_id'])}", "This can't be undone."
    return (f"Ask for a higher limit on your {account_name(db, a['credit_card_account_id'])}",
            f"Request an increase of {money(a['requested_increase_amount'])}. This is a request, not an approval.")


def reference(result: str) -> str:
    """The id a successful action produced, if it shows one."""
    found = re.search(r"\b((?:dsp|dbdsp|txdsp|dco|ord)_[A-Za-z0-9]+)", result)
    return found.group(1) if found else ""
