"""What happened on the live app: chats, outcomes, speed, cost and errors (D68).

Run: uv run python scripts/usage_report.py [--days 7]
Reads Cloud Logging with gcloud, which keeps logs for 30 days.
"""

import argparse
import json
import subprocess
from collections import Counter

QUERY = ('resource.type="cloud_run_revision" AND resource.labels.service_name="bank-teller" '
         'AND (jsonPayload.event="turn" OR severity>=ERROR)')
LIMIT = 10000


def fetch(days: int) -> list[dict]:
    out = subprocess.run(
        ["gcloud", "logging", "read", QUERY, f"--freshness={days}d", f"--limit={LIMIT}", "--format=json"],
        check=True, capture_output=True, text=True,
    )
    return json.loads(out.stdout or "[]")


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else 0


def summarize(entries: list[dict]) -> str:
    payloads = [e.get("jsonPayload", {}) for e in entries]
    turns = [p for p in payloads if p.get("event") == "turn"]
    errors = Counter()
    for entry, payload in zip(entries, payloads):
        if entry.get("severity") in ("ERROR", "CRITICAL"):
            text = payload.get("message") or entry.get("textPayload") or "(no message)"
            errors[text.splitlines()[0][:100]] += 1

    def total(key: str) -> float:
        return sum(t.get(key, 0) for t in turns)

    def counts(title: str, counter: Counter) -> list[str]:
        return [title, *(f"  {n:>5}  {name}" for name, n in counter.most_common(10))] if counter else []

    seconds = [t.get("seconds", 0) for t in turns]
    lines = [
        f"chats: {len({t['conversation_id'] for t in turns})}   turns: {len(turns)}",
        f"seconds per turn: median {percentile(seconds, .5):.1f}, slowest 5% over {percentile(seconds, .95):.1f}",
        f"tokens: {total('prompt_tokens'):.0f} in ({total('cached_tokens'):.0f} cached), "
        f"{total('completion_tokens'):.0f} out",
        f"estimated model cost: ${total('cost_usd'):.4f} (per turn ${total('cost_usd') / max(len(turns), 1):.4f})",
        f"tool calls refused: {total('refused'):.0f}",
        *counts("outcomes", Counter(t.get("outcome") for t in turns)),
        *counts("why handed off or unavailable", Counter(t["reason"] for t in turns if t.get("reason"))),
        *counts("tools used", Counter(name for t in turns for name in t.get("tools", []))),
        *counts("errors", errors),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=7)
    entries = fetch(parser.parse_args().days)
    if len(entries) == LIMIT:
        print(f"note: only the newest {LIMIT} log lines are counted")
    print(summarize(entries) if entries else "nothing logged in that period")


if __name__ == "__main__":
    main()
