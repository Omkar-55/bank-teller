"""Write one short search query per dev task into evals/queries_dev.json.

Run once. The saved file is the test set, so every search method gets the same input.
"""

import json
import os
from pathlib import Path

from bank_teller.llm import chat
from eval_retrieval import is_held_out

OUT = Path("evals/queries_dev.json")
PROMPT = """You are a bank support agent. Below are acting instructions for someone playing a customer.
Imagine the start of that conversation: the customer has said only what they want, not every detail.
Write the ONE search query you would type to find the relevant policy.
At most 12 words. No customer names. Reply with the query only."""


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; delete it to regenerate.")
    folder = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "tau2/domains/banking_knowledge/tasks"
    tasks = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    queries = {}
    for t in tasks:
        if is_held_out(t["id"]):
            continue
        reply = chat([
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": t["user_scenario"]["instructions"]},
        ])
        queries[t["id"]] = reply.text.strip().strip('"')
        print(t["id"], queries[t["id"]], flush=True)
    OUT.write_text(json.dumps(queries, indent=2) + "\n")


if __name__ == "__main__":
    main()
