# syntax=docker/dockerfile:1
# The recipe for the app's image (D46, D47).
FROM python:3.12-slim

# git: needed to install tau2 and to download its data.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# uv, the same version as on the laptop.
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never TAU2_DATA_DIR=/app/data PATH=/app/.venv/bin:$PATH

# Libraries first: this slow step is reused until the dependencies change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Policy data, at the version pinned in uv.lock (D47).
COPY scripts/fetch_data.sh scripts/
RUN bash scripts/fetch_data.sh

# Search vectors, made now so the first customer doesn't wait (D48).
# Only the files this needs, so other code changes don't redo it.
# The key is lent to this one step and is not saved in the image.
COPY bank_teller/__init__.py bank_teller/search.py bank_teller/embed.py bank_teller/
RUN --mount=type=secret,id=openrouter_key,env=OPENROUTER_API_KEY,required=true \
    python -c "from bank_teller.search import default_search; default_search()"

# The rest of our code last, because it changes most often.
COPY bank_teller bank_teller

# Don't run as the administrator. Only the cache folder is writable.
RUN useradd --create-home app && mkdir -p data/cache && chown app data/cache
USER app

EXPOSE 8000
# 0.0.0.0: accept connections from outside the container.
CMD ["uvicorn", "bank_teller.api:app", "--host", "0.0.0.0", "--port", "8000"]
