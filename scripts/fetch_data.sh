#!/usr/bin/env bash
# Download the tau2 banking data (decision D20).
# The data is fetched at the SAME commit as the tau2 package in uv.lock,
# so code and data cannot drift apart. Safe to run again.
set -euo pipefail

cd "$(dirname "$0")/.."

REPO="https://github.com/sierra-research/tau2-bench"
FOLDER="data/tau2/domains/banking_knowledge"

commit=$(sed -nE 's|.*sierra-research/tau2-bench#([0-9a-f]{40}).*|\1|p' uv.lock | head -1)
if [ -z "$commit" ]; then
  echo "error: no tau2 commit found in uv.lock" >&2
  exit 1
fi

if [ -f data/.tau2-commit ] && [ "$(cat data/.tau2-commit)" = "$commit" ]; then
  echo "tau2 data already at $commit"
  exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Fetch only the one folder at the one commit, not the whole repository.
git -C "$tmp" init -q
git -C "$tmp" remote add origin "$REPO"
git -C "$tmp" sparse-checkout set "$FOLDER"
git -C "$tmp" fetch -q --depth 1 --filter=blob:none origin "$commit"
git -C "$tmp" checkout -q FETCH_HEAD

rm -rf "$FOLDER"
mkdir -p "$(dirname "$FOLDER")"
cp -R "$tmp/$FOLDER" "$FOLDER"
echo "$commit" > data/.tau2-commit
echo "fetched $(find "$FOLDER" -type f | wc -l | tr -d ' ') files at $commit"
