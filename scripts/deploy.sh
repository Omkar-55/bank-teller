#!/usr/bin/env bash
# Build the image and put it on Cloud Run, with a PUBLIC link (D66).
# Run scripts/setup_gcp.sh once first. Needs Docker running.
set -euo pipefail

cd "$(dirname "$0")/.."

project=$(gcloud config get-value project 2>/dev/null)
region=${REGION:-asia-southeast1} # Singapore, next to the database
account="bank-teller-run@${project}.iam.gserviceaccount.com"
repo="${region}-docker.pkg.dev/${project}/bank-teller"

# The image is named after the commit, so what is running can be traced to code.
if [ -n "$(git status --porcelain)" ]; then
  echo "error: uncommitted changes. Commit first." >&2
  exit 1
fi
image="${repo}/app:$(git rev-parse --short HEAD)"
model=$(grep -E '^LLM_MODEL=' .env | cut -d= -f2- | tr -d "\"'")

gcloud artifacts repositories describe bank-teller --location "$region" >/dev/null 2>&1 ||
  gcloud artifacts repositories create bank-teller --location "$region" --repository-format docker

# Stored images cost money: keep the newest two.
policy=$(mktemp)
trap 'rm -f "$policy"' EXIT
cat >"$policy" <<'EOF'
[
  {"name": "delete-old", "action": {"type": "Delete"}, "condition": {"tagState": "any"}},
  {"name": "keep-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}}
]
EOF
gcloud artifacts repositories set-cleanup-policies bank-teller --location "$region" \
  --policy "$policy" --no-dry-run >/dev/null

# Cloud Run is Intel/AMD; a Mac with Apple silicon builds ARM unless told otherwise.
# No attestations: they are extra stored files the cleanup above could split apart.
DOCKER_DEFAULT_PLATFORM=linux/amd64 BUILDX_NO_DEFAULT_ATTESTATIONS=1 scripts/build.sh
gcloud auth configure-docker "${region}-docker.pkg.dev" --quiet
docker tag bank-teller "$image"
docker push "$image"

# 0 to 1 instance: nothing runs when idle, and traffic can't multiply the bill.
gcloud run deploy bank-teller --image "$image" --region "$region" \
  --service-account "$account" --port 8000 --memory 1Gi --cpu 1 \
  --min-instances 0 --max-instances 1 --allow-unauthenticated \
  --set-env-vars "LLM_PROVIDER=deepseek,LLM_MODEL=${model},TRUST_PROXY=1" \
  --set-secrets "DEEPSEEK_API_KEY=deepseek-api-key:latest,OPENROUTER_API_KEY=openrouter-api-key:latest,DATABASE_URL=database-url:latest"

url=$(gcloud run services describe bank-teller --region "$region" --format 'value(status.url)')
echo "Deployed: ${url}"
curl -fsS "${url}/ready" && echo
