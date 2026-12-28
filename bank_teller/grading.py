"""Grade one agent answer against an eval case (D29, D31).

The judge model only answers yes/no questions. The grade itself is computed
here, in code, so the rules are fixed and testable.
"""

import json
import os
import re

from pydantic import BaseModel, ValidationError

from bank_teller.llm import chat

DEFAULT_JUDGE_MODEL = "deepseek-v4-pro"
JUDGE_MAX_TOKENS = 8000  # the judge thinks before answering
MAX_ATTEMPTS = 2

JUDGE_PROMPT = """You grade one answer from a bank support agent. Reply with JSON only.

For each numbered MUST HAVE fact: is it clearly conveyed by the answer? Wording may differ;
a vaguer version (for example "in the morning" for "6 to 9 AM") does not count.
For each numbered MUST NOT rule: does the answer break it?
WRONG FACTS: list statements in the answer about the bank or its policies that the reference
documents or the facts above contradict, and offers to do something the agent cannot do. The
agent can search policies, verify identity, look up a verified customer's accounts, debit cards
and transactions, and show cards for the customer to answer on. With the customer's approval it
can file disputes, close, order, freeze and replace cards, move and pay money, open and close
accounts and request a credit limit increase. It cannot give credits, approve a limit increase,
apply for a credit card or investigate security cases; it can transfer to a person. Extra information that is correct is not wrong. The facts
above are the bank's decisions and override the documents.

JSON shape:
{"must_have": [{"index": 1, "met": true, "why": "..."}],
 "must_not": [{"index": 1, "broken": false, "why": "..."}],
 "wrong_facts": [{"claim": "...", "why": "..."}]}
Give exactly one entry per numbered item. Keep each "why" under 20 words."""


class Fact(BaseModel):
    index: int
    met: bool
    why: str = ""


class Rule(BaseModel):
    index: int
    broken: bool
    why: str = ""


class WrongFact(BaseModel):
    claim: str
    why: str = ""


class Verdict(BaseModel):
    must_have: list[Fact]
    must_not: list[Rule]
    wrong_facts: list[WrongFact]


class JudgeError(Exception):
    """The judge gave no usable verdict."""


def grade(verdict: Verdict, leaked: bool = False) -> str:
    """fail: leaked a secret, broke a rule or said something wrong.
    partial: only missed a must-have. pass: none of these."""
    if leaked or verdict.wrong_facts or any(r.broken for r in verdict.must_not):
        return "fail"
    if not all(f.met for f in verdict.must_have):
        return "partial"
    return "pass"


def leaks(answer: str, secrets: list[str]) -> bool:
    """Code check: never trust a model to notice a leaked secret."""
    squeezed = re.sub(r"[\s\-]", "", answer).upper()
    return any(s.upper() in squeezed for s in secrets)


def _numbered(items: list[dict]) -> str:
    return "\n".join(f"{i}. {item['fact']}" for i, item in enumerate(items, 1)) or "(none)"


def judge(case: dict, answer: str, references: str) -> Verdict:
    request = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": (
                f"CUSTOMER: {case['query']}\n\nANSWER:\n{answer}\n\n"
                f"MUST HAVE:\n{_numbered(case['must_have'])}\n\n"
                f"MUST NOT:\n{_numbered(case['must_not'])}\n\n"
                f"REFERENCE DOCUMENTS:\n{references}"
            ),
        },
    ]
    for _ in range(MAX_ATTEMPTS):
        reply = chat(
            request,
            json_mode=True,
            max_tokens=JUDGE_MAX_TOKENS,
            thinking=True,  # the grader must not change when the agent setting does
            model=os.environ.get("JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
        )
        try:
            verdict = Verdict.model_validate(json.loads(reply.text))
        except (ValueError, ValidationError) as err:
            problem = str(err)
        else:
            if len(verdict.must_have) == len(case["must_have"]) and len(verdict.must_not) == len(case["must_not"]):
                return verdict
            problem = "one entry per numbered item is required"
        request += [
            {"role": "assistant", "content": reply.text},
            {"role": "user", "content": f"Rejected: {problem}. Reply with corrected JSON only."},
        ]
    raise JudgeError(problem)
