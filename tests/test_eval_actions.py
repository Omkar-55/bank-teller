"""The action eval's bookkeeping: no network and no cost."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_actions import journey, reading, score  # noqa: E402


def test_reading_counts_each_required_document_once():
    got = reading(["a", "b", "c"], {"b": "Title", "x": "Other"})
    assert got == {"needed": 3, "seen": 1, "read": 2, "missed": ["a", "c"]}


def test_a_journey_carries_its_required_documents():
    assert journey("085")["documents"]


def test_the_score_reports_reading_without_changing_the_result():
    session = SimpleNamespace(bank_actions=[], retrieved={"a": "Title"}, verified_user_id=None)
    bot = SimpleNamespace(session=session, escalated=False, handoff_reason="")
    scored = score({"documents": ["a", "b"], "expect": []}, bot, [])
    assert scored["result"] == "pass" and scored["documents"]["seen"] == 1
