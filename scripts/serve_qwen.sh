#!/usr/bin/env bash
# Start a vLLM server for Qwen3.5-4B. Run it on a GPU machine (course cluster or Colab),
# in an environment where vLLM is installed (pip install vllm), not in this project's env.
#
#   bash scripts/serve_qwen.sh                  # defaults below
#   DTYPE=half bash scripts/serve_qwen.sh       # T4 GPUs have no bfloat16
#   bash scripts/serve_qwen.sh --revision <sha> # pin the exact weights you report
#
# Before the pilot, check the tool-call parser against the vLLM recipe for Qwen3.5, and keep
# every setting the same from the pilot to the full run (see docs/qwen_server.md).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
PORT="${PORT:-8000}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"
DTYPE="${DTYPE:-auto}"
MAX_LEN="${MAX_LEN:-16384}"

exec vllm serve "${MODEL}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_LEN}" \
  --enable-auto-tool-choice \
  --tool-call-parser "${TOOL_PARSER}" \
  --seed 0 \
  "$@"
