"""Turn texts into vectors through OpenRouter (D23)."""

import os

from openai import OpenAI

DEFAULT_EMBED_MODEL = "qwen/qwen3-embedding-8b"
BATCH_SIZE = 32  # 64 policy documents at once gets a 404 from OpenRouter


def embed_model() -> str:
    return os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example).")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=60, max_retries=3)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        reply = client.embeddings.create(model=embed_model(), input=batch, encoding_format="float")
        vectors += [item.embedding for item in sorted(reply.data, key=lambda item: item.index)]
    return vectors
