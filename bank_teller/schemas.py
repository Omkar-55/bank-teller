"""Output schemas for model replies (decision D13).

The model's JSON is validated against these classes. A value outside the
allowed lists is rejected instead of silently flowing into agent logic.
"""

from typing import Literal

from pydantic import BaseModel


class Classification(BaseModel):
    intent: Literal[
        "card_dispute",
        "lost_card",
        "balance_question",
        "transfer_help",
        "other",
    ]
    urgency: Literal["low", "medium", "high"]
