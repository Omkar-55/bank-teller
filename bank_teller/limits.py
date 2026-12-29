"""Rate limits for /chat (D43). Every accepted request costs model tokens."""

import os
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta

DEFAULT_PER_MINUTE = 10  # per visitor
DEFAULT_PER_VISITOR_PER_DAY = 20
DEFAULT_PER_DAY = 50  # all visitors together; this is the spending cap (D60)


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after  # seconds


class VisitorLimit:
    """Requests per address, per minute and per 24 hours. In memory: resets on restart."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()  # requests run on several threads

    def check(self, visitor: str) -> None:
        per_minute = int(os.environ.get("CHAT_PER_MINUTE", DEFAULT_PER_MINUTE))
        per_day = int(os.environ.get("CHAT_PER_VISITOR_PER_DAY", DEFAULT_PER_VISITOR_PER_DAY))
        day = 24 * 60 * 60
        with self._lock:
            now = self._clock()
            # Forget visitors with nothing in the last day, so memory doesn't keep growing.
            for key in [k for k, hits in self._hits.items() if now - hits[-1] >= day]:
                del self._hits[key]
            hits = self._hits.setdefault(visitor, deque())
            while hits and now - hits[0] >= day:
                hits.popleft()
            if len(hits) >= per_day:
                raise RateLimited("you've reached today's message limit, try again tomorrow",
                                  int(day - (now - hits[0])) + 1)
            recent = [at for at in hits if now - at < 60]
            if len(recent) >= per_minute:
                raise RateLimited("too many requests, slow down", int(60 - (now - recent[0])) + 1)
            hits.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def check_daily_limit(store) -> None:
    """Counted from the saved chats, so a restart doesn't reset it (UTC day)."""
    now = datetime.now(UTC)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if store.messages_since(midnight) >= int(os.environ.get("CHAT_PER_DAY", DEFAULT_PER_DAY)):
        seconds = int((midnight + timedelta(days=1) - now).total_seconds()) + 1
        raise RateLimited("daily limit reached, try again tomorrow", seconds)
