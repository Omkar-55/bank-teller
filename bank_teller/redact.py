"""Mask sensitive numbers before text is written to logs."""

import re

# 8 or more digits, optionally split by single spaces or dashes:
# card numbers, account numbers. The last 4 stay, to help debugging.
_LONG_NUMBER = re.compile(r"\d(?:[ -]?\d){7,}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def redact(text: str) -> str:
    """Return text with long numbers masked. Does not catch names or addresses."""

    def mask(match: re.Match) -> str:
        if _ISO_DATE.fullmatch(match.group()):
            return match.group()
        digits = re.sub(r"\D", "", match.group())
        return f"****{digits[-4:]}"

    return _LONG_NUMBER.sub(mask, text)
