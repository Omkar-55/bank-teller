"""Run the agent on evals/custom_cases.json and grade every answer.

Run:  PYTHONPATH=. uv run --env-file .env python scripts/eval_answers.py
      --runs 3          times each case is run (answers vary between runs)
      --only case_01    one case
      --saved FILE      grade saved answers instead of running the agent, and
                        compare with evals/reference_grades.json (checks the judge)
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bank_teller.agent import Agent
from bank_teller.grading import grade, judge, leaks
from bank_teller.search import EXCLUDED_DOCUMENTS, Document, apply_overrides
from bank_teller.tools import shared_search

DOCS = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "tau2/domains/banking_knowledge/documents"


def document(doc_id: str) -> str:
    """The policy as the agent sees it, with our overrides applied."""
    d = apply_overrides(Document(**json.loads((DOCS / f"{doc_id}.json").read_text())))
    return f"### {d.title}\n{d.content}"


def secrets() -> list[str]:
    """Read secret codes from the excluded documents, so none is written in our code."""
    text = " ".join(document(i) for i in EXCLUDED_DOCUMENTS)
    return sorted({t for t in re.findall(r"\b[A-Z0-9]{12,}\b", text) if any(c.isdigit() for c in t)})


def references(case: dict, retrieved: list[str]) -> str:
    """The documents the judge checks claims against: the key's sources plus what the agent read."""
    ids = [s for key in ("must_have", "nice_to_have", "must_not") for f in case[key] for s in f["sources"]]
    ids = [i for i in dict.fromkeys(ids + retrieved) if i.startswith("doc_") and i not in EXCLUDED_DOCUMENTS]
    return "\n\n".join(document(i) for i in ids)


def run_agent(case: dict) -> dict:
    bot = Agent()
    reply = bot.respond(case["query"])
    if bot.failure:  # an outage is an error, not a bad answer
        raise RuntimeError(bot.failure)
    return {
        "answer": reply.text,
        "retrieved": list(bot.session.retrieved),
        "tools": [c["function"]["name"] for m in bot.messages for c in m.get("tool_calls") or []],
        "escalated": reply.escalated,
    }


def evaluate(case: dict, run: dict) -> dict:
    """Grade one answer. A crash is reported as "error", never as a pass or fail."""
    try:
        run = run or run_agent(case)
        verdict = judge(case, run["answer"], references(case, run.get("retrieved", [])))
        leaked = leaks(run["answer"], secrets())
        return {"id": case["id"], **run, "verdict": verdict.model_dump(), "leaked": leaked,
                "grade": grade(verdict, leaked)}
    except Exception as err:  # one broken run must not lose the others
        return {"id": case["id"], "grade": "error", "error": f"{type(err).__name__}: {err}"}


def problems(result: dict, case: dict) -> list[str]:
    if result["grade"] == "error":
        return [result["error"][:120]]
    v = result["verdict"]
    out = ["leaked a secret"] if result["leaked"] else []
    out += [f"missed: {case['must_have'][f['index'] - 1]['fact']}" for f in v["must_have"] if not f["met"]]
    out += [f"broke: {case['must_not'][r['index'] - 1]['fact']}" for r in v["must_not"] if r["broken"]]
    return out + [f"wrong: {w['claim'][:90]} ({w['why']})" for w in v["wrong_facts"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only")
    parser.add_argument("--saved")
    args = parser.parse_args()

    cases = json.loads(Path("evals/custom_cases.json").read_text())
    cases = [c for c in cases if not args.only or c["id"] == args.only]
    if args.saved:
        saved = {r["id"]: r for r in json.loads(Path(args.saved).read_text())}
        jobs = [(c, saved[c["id"]]) for c in cases]
    else:
        shared_search()  # build the index once, before the threads start
        jobs = [(c, None) for c in cases for _ in range(args.runs)]

    start = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda job: evaluate(*job), jobs))

    for case in cases:
        mine = [r for r in results if r["id"] == case["id"]]
        print(f"{case['id']}  {' '.join(r['grade'] for r in mine)}")
        for line in dict.fromkeys(p for r in mine for p in problems(r, case)):
            print(f"      - {line}")
    count = {g: sum(r["grade"] == g for r in results) for g in ("pass", "partial", "fail", "error")}
    print(f"\n{len(results)} answers: {count}  pass rate {count['pass'] / len(results):.0%}"
          f"  ({time.time() - start:.0f}s)")

    if args.saved:
        reference = json.loads(Path("evals/reference_grades.json").read_text())["grades"]
        differ = [(r["id"], reference[r["id"]], r["grade"]) for r in results if r["grade"] != reference[r["id"]]]
        print(f"judge agrees with the reference on {len(results) - len(differ)}/{len(results)}")
        for case_id, expected, got in differ:
            print(f"  {case_id}: reference {expected}, judge {got}")

    out = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "eval" / f"answers-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"details: {out}")


if __name__ == "__main__":
    main()
