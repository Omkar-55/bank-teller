"""Classify a customer conversation (decisions D13, D14, D15)."""

import json
import logging

from pydantic import ValidationError

from bank_teller.llm import chat
from bank_teller.redact import redact
from bank_teller.schemas import Classification

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # first try plus one retry (D13)


class ClassificationError(Exception):
    """The model gave no valid classification. The caller escalates (D14)."""


def _system_prompt() -> str:
    # Built from the schema, so allowed values live in one place (D15).
    schema = json.dumps(Classification.model_json_schema())
    return (
        "You classify a bank customer's conversation. "
        "Reply with only a JSON object that matches this JSON schema, "
        f"using the allowed values exactly: {schema}"
    )


def classify(messages: list[dict]) -> Classification:
    """Return the Classification for a conversation (list of chat messages).

    Raises ClassificationError if both attempts fail validation.
    """
    request = [{"role": "system", "content": _system_prompt()}, *messages]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = chat(request, json_mode=True)
        try:
            return Classification.model_validate_json(reply.text)
        except ValidationError as err:
            log.warning(
                "classification attempt %d invalid; raw output: %r",
                attempt,
                redact(reply.text),
            )
            last_error = err
            # Show the model its bad answer and why it was rejected.
            request += [
                {"role": "assistant", "content": reply.text},
                {
                    "role": "user",
                    "content": f"That JSON was rejected: {err}. "
                    "Reply again with corrected JSON only.",
                },
            ]

    raise ClassificationError(
        f"No valid classification after {MAX_ATTEMPTS} attempts"
    ) from last_error
