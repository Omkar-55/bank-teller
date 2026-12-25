#!/usr/bin/env bash
# Build the app's image. Run from anywhere: scripts/build.sh
# Needs OPENROUTER_API_KEY in .env, or already set (as in CI).
set -euo pipefail

cd "$(dirname "$0")/.."

build=(docker build --secret id=openrouter_key,env=OPENROUTER_API_KEY -t bank-teller .)
if [ -f .env ]; then
  uv run --env-file .env "${build[@]}"
else
  "${build[@]}"
fi
