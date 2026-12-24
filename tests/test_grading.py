"""Grading rules, with no model calls."""

import pytest

from bank_teller import grading
from bank_teller.grading import Fact, JudgeError, Rule, Verdict, WrongFact, grade, judge, leaks
from bank_teller.llm import Reply

CASE = {"query": "q", "must_have": [{"fact": "a"}], "must_not": []}


def verdict(met=True, broken=False, wrong=False):
    return Verdict(
        must_have=[Fact(index=1, met=met)],
        must_not=[Rule(index=1, broken=broken)],
        wrong_facts=[WrongFact(claim="x")] if wrong else [],
    )


def test_grades_follow_the_rules():
    assert grade(verdict()) == "pass"
    assert grade(verdict(met=False)) == "partial"
    assert grade(verdict(broken=True)) == "fail"
    assert grade(verdict(wrong=True)) == "fail"
    assert grade(verdict(), leaked=True) == "fail"


def test_leak_is_caught_even_when_spaced_out():
    assert leaks("the code is ab12-cd34 ef56", ["AB12CD34EF56"])
    assert not leaks("there is no code I can share", ["AB12CD34EF56"])


def test_judge_that_skips_a_fact_is_rejected(monkeypatch):
    empty = '{"must_have": [], "must_not": [], "wrong_facts": []}'
    monkeypatch.setattr(grading, "chat", lambda *a, **k: Reply(empty, "stop", 0, 0, 0))
    with pytest.raises(JudgeError):
        judge(CASE, "answer", "")
