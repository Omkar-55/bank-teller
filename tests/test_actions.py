"""Cards and approvals, with a fake model: no network and no cost."""

import json

import pytest
from fastapi.testclient import TestClient

from bank_teller import actions
from bank_teller import agent as agent_module
from bank_teller.agent import Agent, StaleCard
from bank_teller.api import app, get_store, visitor_limit
from bank_teller.llm import LLMTruncatedError, Reply, ToolCall
from bank_teller.store import MemoryStore
from bank_teller.tools import ToolSession

SARAH = "cec8333d41"
CARD = "dbc_c8feebe975cf"
CHARGE = "btxn_28eee7145c29"
EVERGREEN = "chk_cec8333d41_evergreen"

PLAN = [
    {"tool": actions.DISPUTE_DEBIT, "arguments": {
        "transaction_id": CHARGE, "card_id": CARD, "dispute_category": "card_present_fraud",
        "discovery_date": "11/14/2025", "transaction_type": "signature_purchase", "card_in_possession": True,
        "pin_compromised": "no", "contacted_merchant": False, "police_report_filed": False,
        "provisional_credit_eligible": True, "customer_max_liability_amount": 50,
        "card_action": "close_and_reissue", "disputed_amount": 9999}},
    {"tool": actions.CLOSE_DEBIT, "arguments": {"card_id": CARD, "reason": "fraud_suspected"}},
    {"tool": actions.ORDER_DEBIT, "arguments": {"account_id": EVERGREEN, "delivery_fee": 500,
                                                "shipping_address": "1 Attacker Road"}},
]


def verified():
    session = ToolSession()
    session.verified_user_id = SARAH
    return session


def propose(session, plan):
    return session.show("propose_actions", json.dumps({"answer": "", "question": "Here is the plan.", "actions": plan}))


def status(session):
    return session._db.debit_cards.data[CARD]["status"]


def test_proposing_changes_nothing_and_code_fills_the_facts():
    session = verified()
    assert propose(session, PLAN) == ""
    assert status(session) == "ACTIVE"
    dispute, _, order = session.pending["actions"]
    assert dispute["args"]["disputed_amount"] == 347.99  # not the model's 9999
    assert order["args"]["delivery_fee"] == 0
    assert "Attacker" not in order["args"]["shipping_address"]


def test_approval_runs_the_plan_and_survives_a_reload():
    session = verified()
    propose(session, PLAN)
    outcomes = session.run_approved(session.pending["actions"], statement=True)
    assert [o["ok"] for o in outcomes] == [True, True, True]
    assert status(session) != "ACTIVE"
    fresh = ToolSession()
    assert status(fresh) == "ACTIVE"  # another chat is not affected
    fresh.replay(session.bank_actions)
    assert status(fresh) != "ACTIVE"


@pytest.mark.parametrize("plan", [
    [{"tool": "apply_statement_credit_8472", "arguments": {}}],  # bank giving money
    [{"tool": actions.CLOSE_DEBIT, "arguments": {"card_id": "nope", "reason": "lost"}}],
    [PLAN[2]],  # would fail: the old card is still active
])
def test_bad_plans_are_refused(plan):
    session = verified()
    assert propose(session, plan).startswith(("Refused", "Error"))
    assert session.pending is None


def test_cannot_touch_another_customer():
    session = verified()
    other = next(c for c in session._db.debit_cards.data.values() if c["user_id"] != SARAH)
    refused = propose(session, [{"tool": actions.FREEZE, "arguments": {"card_id": other["card_id"]}}])
    assert refused.startswith("Refused")


def test_cards_need_verification():
    assert propose(ToolSession(), PLAN).startswith("Refused")


def model_says(monkeypatch, *replies):
    queue = list(replies)

    def fake_chat(messages, **kwargs):
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(agent_module, "chat", fake_chat)


def reply(text="", calls=()):
    return Reply(text, "stop", 0, 0, 0, tuple(calls), {"role": "assistant", "content": text})


def plan_call():
    return ToolCall("1", "propose_actions", json.dumps({"answer": "", "question": "Here is the plan.", "actions": PLAN}))


def test_only_the_card_on_screen_can_be_approved(monkeypatch):
    model_says(monkeypatch, reply(calls=[plan_call()]), reply("All done."))
    bot = Agent(verified())
    card = bot.respond("fix it").components[0]
    with pytest.raises(StaleCard):
        bot.answer_card({"component_id": "made-up", "approved": True})
    done = bot.answer_card({"component_id": card["id"], "approved": True, "statement": True})
    assert done.components[0]["type"] == "receipt"
    with pytest.raises(StaleCard):  # a second click does nothing
        bot.answer_card({"component_id": card["id"], "approved": True})


def test_saying_no_changes_nothing(monkeypatch):
    model_says(monkeypatch, reply(calls=[plan_call()]), reply("Okay."))
    bot = Agent(verified())
    card = bot.respond("fix it").components[0]
    bot.answer_card({"component_id": card["id"], "approved": False})
    assert status(bot.session) == "ACTIVE" and bot.session.bank_actions == []


def test_stream_ends_with_the_same_shape_as_chat(monkeypatch):
    model_says(monkeypatch, reply("Hello"))
    app.dependency_overrides[get_store] = lambda store=MemoryStore(): store
    try:
        body = TestClient(app).post("/chat/stream", json={"message": "hi"}).text
    finally:
        app.dependency_overrides.clear()
        visitor_limit.reset()
    assert "event: done" in body and '"reply": "Hello"' in body


def valeria():
    session = ToolSession()
    session.verified_user_id = "a7c2f85d91"  # already has one open dispute on the Light Blue account
    return session


def dispute(transaction_id, card_id="dbc_82b5d1a6f3"):
    return {"tool": actions.DISPUTE_DEBIT, "arguments": {
        **PLAN[0]["arguments"], "transaction_id": transaction_id, "card_id": card_id}}


TECHWORLD, EVERYONEPAY = "btxn_c2g7f43h6g89", "btxn_b1f6e32g5f78"


def test_open_disputes_count_against_the_account_limit():
    session = valeria()
    assert propose(session, [dispute(TECHWORLD)]) == ""  # the second of two
    refusal = propose(valeria(), [dispute(TECHWORLD), dispute(EVERYONEPAY)])
    assert refusal.startswith("Refused") and "allows 2 open disputes" in refusal


def test_the_same_charge_cannot_be_disputed_twice():
    session = valeria()
    refusal = propose(session, [dispute(TECHWORLD), dispute(TECHWORLD)])
    assert "already been disputed" in refusal
    assert session.pending is None


def test_a_charge_older_than_60_days_is_refused():
    session = valeria()
    session._db.bank_account_transaction_history.data[TECHWORLD]["date"] = "09/01/2025"
    assert "days old" in propose(session, [dispute(TECHWORLD)])


def test_disputes_are_only_listed_for_the_verified_customer():
    session = valeria()
    mine = session.execute("get_debit_dispute_status_7483", json.dumps({"user_id": "a7c2f85d91"}))
    assert "dsp_5a5e134f5b86" in mine
    other = session.execute("get_debit_dispute_status_7483", json.dumps({"user_id": SARAH}))
    assert other.startswith("Refused")


def test_code_fills_the_card_digits_for_a_credit_dispute():
    session = ToolSession()
    session.verified_user_id = "890389b165"
    action = actions.prepare(session._db, "890389b165", actions.DISPUTE_CREDIT, {
        "transaction_id": "txn_e45e7acb56a0", "card_action": "keep_active", "card_last_4_digits": "0000",
        "contacted_merchant": False, "issue_noticed_date": "11/14/2025",
        "dispute_reason": "unauthorized_fraudulent_charge", "resolution_requested": "full_refund",
        "eligible_for_provisional_credit": True})
    assert action["args"]["card_last_4_digits"] == "5320"  # what the benchmark expects
    assert "card_last_4_digits" not in actions.guide()


def test_a_cut_off_reply_is_retried_once_without_thinking(monkeypatch):
    asked = []

    def fake(messages, **options):
        asked.append(options["thinking"])
        if options["thinking"]:
            raise LLMTruncatedError("cut off")
        return Reply(text="Here is your answer.", finish_reason="stop", prompt_tokens=1, completion_tokens=1,
                     latency_s=0, tool_calls=(), message={"role": "assistant", "content": "Here is your answer."},
                     model="fake", thinking=False)

    monkeypatch.setattr(agent_module, "chat", fake)
    reply = Agent(thinking=True).respond("hi")
    assert reply.text == "Here is your answer." and not reply.escalated
    assert asked == [True, False]


def test_no_new_card_after_a_stolen_report_by_an_unknown_caller():
    session = verified()
    reply = propose(session, [{"tool": actions.ORDER_DEBIT, "arguments": {"account_id": "chk_cec8333d41_blue"}}])
    assert reply.startswith("Refused:") and "unknown caller" in reply
    assert session.pending is None
