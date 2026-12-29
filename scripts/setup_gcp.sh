#!/usr/bin/env bash
# One-time setup before the first deploy (D66). Run it yourself: it handles your keys.
# Creates the production database tables, saves the three secrets in Google Secret
# Manager, and creates the account the app runs as, which can read only those.
# Safe to run again (each run saves a new version of the secrets).
set -euo pipefail

cd "$(dirname "$0")/.."

project=$(gcloud config get-value project 2>/dev/null)
account="bank-teller-run@${project}.iam.gserviceaccount.com"
echo "Google Cloud project: ${project}"

from_env() { { grep -E "^$1=" .env || true; } | head -1 | cut -d= -f2- | sed -E "s/^['\"]//; s/['\"]$//"; }

deepseek=$(from_env DEEPSEEK_API_KEY)
openrouter=$(from_env OPENROUTER_API_KEY)
if [ -z "$deepseek" ] || [ -z "$openrouter" ]; then
  echo "error: DEEPSEEK_API_KEY and OPENROUTER_API_KEY must be set in .env" >&2
  exit 1
fi

# Typed, not read from .env: .env holds the dev branch.
read -rsp "Paste the Neon PRODUCTION connection string (it stays hidden), then Enter: " database
echo
case "$database" in
  postgres://* | postgresql://*) ;;
  *) echo "error: that doesn't start with postgresql://" >&2; exit 1 ;;
esac
if [ "$database" = "$(from_env DATABASE_URL)" ]; then
  echo "error: that is the dev database from .env. Pick the production branch in Neon." >&2
  exit 1
fi

echo "Creating tables..."
DATABASE_URL="$database" uv run python scripts/create_tables.py

gcloud services enable iam.googleapis.com secretmanager.googleapis.com
gcloud iam service-accounts describe "$account" >/dev/null 2>&1 ||
  gcloud iam service-accounts create bank-teller-run --display-name "Bank Teller app"

save() { # name value
  gcloud secrets describe "$1" >/dev/null 2>&1 ||
    gcloud secrets create "$1" --replication-policy automatic
  printf '%s' "$2" | gcloud secrets versions add "$1" --data-file=-
  gcloud secrets add-iam-policy-binding "$1" --member "serviceAccount:${account}" \
    --role roles/secretmanager.secretAccessor >/dev/null
}
save deepseek-api-key "$deepseek"
save openrouter-api-key "$openrouter"
save database-url "$database"

echo "Done. Secrets saved: deepseek-api-key, openrouter-api-key, database-url"
