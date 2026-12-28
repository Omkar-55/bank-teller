"""The identity guard. No model calls, so these are fast and free.

Needs the tau2 data: run scripts/fetch_data.sh first.
"""

import json

import pytest

from bank_teller.search import Document
from bank_teller.tools import ToolSession

CARDS = "get_credit_card_accounts_by_user"


@pytest.fixture
def session():
    return ToolSession()


@pytest.fixture
def customer(session):
    return session._db.users.data["123"]


def call(session, tool, **args):
    return session.execute(tool, json.dumps(args))


def verify(session, customer):
    return call(session, "log_verification", user_id=customer["user_id"],
                date_of_birth=customer["date_of_birth"], phone_number=customer["phone_number"])


def test_email_lookup_reveals_only_the_user_id(session, customer):
    result = call(session, "get_user_information_by_email", email=customer["email"])
    assert result == f"user_id: {customer['user_id']}"


def test_protected_tool_refuses_before_verification(session, customer):
    assert call(session, CARDS, user_id=customer["user_id"]).startswith("Refused")


def test_two_matching_details_unlock(session, customer):
    assert verify(session, customer) == "Identity verified."
    assert not call(session, CARDS, user_id=customer["user_id"]).startswith("Refused")


def test_one_matching_detail_is_not_enough(session, customer):
    result = call(session, "log_verification", user_id=customer["user_id"],
                  date_of_birth=customer["date_of_birth"], phone_number="000-000-0000")
    assert result.startswith("Verification failed")
    assert session.verified_user_id is None


def test_verified_customer_cannot_read_someone_else(session, customer):
    verify(session, customer)
    other = next(u for u in session._db.users.data if u != customer["user_id"])
    assert call(session, CARDS, user_id=other).startswith("Refused")


def test_locked_after_three_failures(session, customer):
    for _ in range(3):
        call(session, "log_verification", user_id=customer["user_id"])
    assert verify(session, customer).startswith("Refused")


def test_bad_arguments_do_not_crash(session):
    assert session.execute("get_user_information_by_email", "not json").startswith("Error")
    assert session.execute("get_current_time", '{"x": "1"}').startswith("Error")
    assert session.execute("delete_everything", "{}").startswith("Error")


class FakeSearch:
    def search(self, query, k=10):
        return [Document("doc_fees", "Fees", "No annual fee.")]


def test_policy_search_needs_no_verification_and_records_sources():
    session = ToolSession(search=FakeSearch())
    assert "No annual fee." in call(session, "search_policies", query="fee")
    assert session.retrieved == {"doc_fees": "Fees"}


CARDS_TOOL = "get_debit_cards_by_account_id_7823"
HISTORY_TOOL = "get_bank_account_transactions_9173"


def account_of(session, user_id, mine=True):
    """A checking account that does (or does not) belong to this customer."""
    return next(a["account_id"] for a in session._db.accounts.data.values()
                if a["class"] == "checking" and (a["user_id"] == user_id) is mine)


@pytest.fixture
def account_holder(session):
    user_id = "cec8333d41"
    return session._db.users.data[user_id]


@pytest.mark.parametrize("tool", [CARDS_TOOL, HISTORY_TOOL])
def test_account_tools_need_verification_and_ownership(session, account_holder, tool):
    mine = account_of(session, account_holder["user_id"])
    theirs = account_of(session, account_holder["user_id"], mine=False)
    assert call(session, tool, account_id=mine).startswith("Refused")
    verify(session, account_holder)
    assert not call(session, tool, account_id=mine).startswith(("Refused", "Error"))
    assert call(session, tool, account_id=theirs).startswith("Refused")
    assert call(session, tool, account_id="chk_nope").startswith("Refused")
    assert call(session, tool).startswith("Error")


def test_debit_cards_never_include_the_cvv(session, account_holder):
    verify(session, account_holder)
    result = call(session, CARDS_TOOL, account_id=account_of(session, account_holder["user_id"]))
    assert "last_4" in result
    assert "cvv" not in result.lower()
