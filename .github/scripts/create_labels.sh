#!/usr/bin/env bash
# Create (or update) the issue labels used to track the work split.
# Safe to re-run: --force updates a label that already exists.
#
# Needs the GitHub CLI, logged in:  brew install gh && gh auth login
# Run from anywhere inside the repo:  bash .github/scripts/create_labels.sh

set -euo pipefail

if ! command -v gh >/dev/null 2>&1; then
  echo "error: the GitHub CLI (gh) is not installed. Run: brew install gh && gh auth login" >&2
  exit 1
fi

if ! gh auth status >/dev/null 2>&1; then
  echo "error: gh is not logged in. Run: gh auth login" >&2
  exit 1
fi

# name | colour (hex, no #) | description
labels=(
  "data|1D76DB|Loading, cleaning, query functions, task generation"
  "agents|5319E7|Tools, registry, runner, perturbation, controller"
  "models|0E8A16|Model adapters, FakeAdapter, GPU server, experiment runs"
  "eval|FBCA04|Graders, failure classifier, metrics, scoring"
  "app|C5DEF5|Streamlit app, views and charts"
  "tests|BFD4F2|Tests, fixtures, CI"
  "docs|D4C5F9|README, report, slides"
  "contract|B60205|Changes a shared interface: both owners must review"
  "blocked|E99695|Waiting on the other person"
)

repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
echo "Creating labels in ${repo}"

for entry in "${labels[@]}"; do
  IFS="|" read -r name color description <<<"${entry}"
  gh label create "${name}" --color "${color}" --description "${description}" --force
  echo "  ok  ${name}"
done

echo "Done. See them at https://github.com/${repo}/labels"
