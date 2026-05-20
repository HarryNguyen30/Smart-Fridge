#!/usr/bin/env bash
# Push this repo to a Hugging Face Space (Gradio).
# Prerequisites: huggingface-cli login, git-lfs installed
set -euo pipefail

SPACE_ID="${HF_SPACE:-MinhTien30122003/smart-fridge}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$REPO_ROOT"

if ! command -v huggingface-cli &>/dev/null && ! command -v hf &>/dev/null; then
  echo "Install: pip install huggingface_hub"
  exit 1
fi

if ! git rev-parse --git-dir &>/dev/null; then
  git init
fi

git lfs install 2>/dev/null || true

if ! git remote get-url space &>/dev/null; then
  git remote add space "https://huggingface.co/spaces/${SPACE_ID}"
fi

git add -A
git status
echo ""
echo "Commit if needed, then run:"
echo "  git push space HEAD:main"
echo ""
echo "Create the Space first if it does not exist:"
echo "  https://huggingface.co/new-space?sdk=gradio"
