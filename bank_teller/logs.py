"""Structured logs: one JSON object per line, which Cloud Logging can search (D68).

Never put message text, tool arguments or tool results in a log: they hold personal data.
"""

import json
import logging
import sys
from datetime import UTC, datetime

# USD per million tokens at off-peak: (input found in the provider's cache, other input, output).
# From api-docs.deepseek.com/quick_start/pricing, read 2026-12-29. Peak hours cost double.
PRICES = {"deepseek-flash": (0.003, 0.15, 0.6), "deepseek-v4-pro": (0.022, 0.66, 1.98)}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {"severity": record.levelname, "logger": record.name, "message": record.getMessage(),
                **getattr(record, "fields", {})}
        if record.exc_info:
            line["message"] += "\n" + self.formatException(record.exc_info)
        return json.dumps(line)


def setup() -> None:
    """Send the app's own INFO lines to stdout. Without this Python drops them."""
    logger = logging.getLogger("bank_teller")
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def cost_usd(model: str, prompt: int, cached: int, completion: int, when: datetime | None = None) -> float:
    """An estimate for one call. Unknown models count as 0. The provider's bill is the truth."""
    hit, miss, out = PRICES.get(model, (0, 0, 0))
    when = when or datetime.now(UTC)
    # Peak: weekdays 01-04 and 06-10 UTC. Chinese holidays are ignored, so this can only overestimate.
    peak = 2 if when.weekday() < 5 and (1 <= when.hour < 4 or 6 <= when.hour < 10) else 1
    return peak * (cached * hit + (prompt - cached) * miss + completion * out) / 1_000_000
