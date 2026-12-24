"""Recall@k: what share of each task's required documents does search return?

Held-out tasks are skipped unless --held-out is passed. Do not tune against them.
--embeddings or --hybrid replaces BM25.

Run: PYTHONPATH=. uv run --env-file .env python scripts/eval_retrieval.py --cases --hybrid --cases scores evals/custom_cases.json.
"""

import json
import os
import sys
from pathlib import Path
from statistics import mean

from bank_teller.search import BM25Search, EmbeddingSearch, HybridSearch, load_documents

KS = (5, 10, 20)


def is_held_out(task_id: str) -> bool:
    return int(task_id.split("_")[1]) % 10 in (0, 3, 7)


def recall(found: list[str], required: list[str]) -> float:
    return len(set(found) & set(required)) / len(set(required))


def build_search():
    documents = load_documents()
    cache = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "cache"
    if "--hybrid" in sys.argv:
        return HybridSearch([BM25Search(documents), EmbeddingSearch(documents, cache_dir=cache)])
    if "--embeddings" in sys.argv:
        return EmbeddingSearch(documents, cache_dir=cache)
    return BM25Search(documents)


def score_cases(search) -> None:
    cases = json.loads(Path("evals/custom_cases.json").read_text())
    ranked = [[d.id for d in search.search(c["query"], max(KS))] for c in cases]
    scored = [(c, found) for c, found in zip(cases, ranked) if c["required_documents"]]
    print(f"custom cases: {len(scored)} scored for recall")
    for k in KS:
        scores = [recall(found[:k], c["required_documents"]) for c, found in scored]
        print(f"recall@{k:<3} {mean(scores):.2f}")
    print()
    for c, found in zip(cases, ranked):
        if banned := c.get("must_not_retrieve"):
            print(f"{c['id']}  {'FAIL: returned' if set(found) & set(banned) else 'ok: withheld'} {banned}")
            continue
        need = c["required_documents"]
        ranks = [found.index(d) + 1 if d in found else "-" for d in need]
        print(f"{c['id']}  found {len(set(found[:10]) & set(need))}/{len(need)} in top 10, ranks {ranks}")


def main() -> None:
    if "--cases" in sys.argv:
        score_cases(build_search())
        return
    held_out = "--held-out" in sys.argv
    folder = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "tau2/domains/banking_knowledge/tasks"
    tasks = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    tasks = [t for t in tasks if is_held_out(t["id"]) == held_out]
    search = build_search()

    # --scenario searches with the whole acting script (the old, unrealistic input).
    if "--scenario" in sys.argv or held_out:
        queries = {t["id"]: t["user_scenario"]["instructions"] for t in tasks}
    else:
        queries = json.loads(Path("evals/queries_dev.json").read_text())
    results = {t["id"]: [d.id for d in search.search(queries[t["id"]], max(KS))] for t in tasks}

    print(f"{'held-out' if held_out else 'dev'} tasks: {len(tasks)}")
    for k in KS:
        scores = [recall(results[t["id"]][:k], t["required_documents"]) for t in tasks]
        print(f"recall@{k:<3} {mean(scores):.2f}")
    worst = sorted(tasks, key=lambda t: recall(results[t["id"]][:10], t["required_documents"]))[:3]
    for t in worst:
        missed = [d for d in t["required_documents"] if d not in results[t["id"]][:10]]
        print(f"\n{t['id']}: missed {len(missed)}/{len(t['required_documents'])}, e.g. {missed[:3]}")
        print(f"  got instead: {results[t['id']][:3]}")


if __name__ == "__main__":
    main()
