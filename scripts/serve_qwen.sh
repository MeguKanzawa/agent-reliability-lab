#!/usr/bin/env bash
# Start a vLLM server for Qwen3.5-4B (Person B's model). Run it on a GPU machine (a free Colab
# T4, or the course cluster) where vLLM is installed, not in this project's env.
# docs/qwen_server.md has the full walkthrough.
#
#   bash scripts/serve_qwen.sh                  # the settings the results are reported with
#   PORT=8002 bash scripts/serve_qwen.sh        # any setting below can be overridden
#
# Extra arguments are passed on to `vllm serve`. The settings match scripts/serve_llama.sh
# wherever the models allow, so both models are served the same way. Keep every setting the
# same for the whole run, and report them with the results.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
REVISION="${REVISION:-851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"  # exact weights, 2026-03-02
PORT="${PORT:-8000}"                       # Llama's server uses 8001
DTYPE="${DTYPE:-half}"                     # float16: T4 GPUs have no bfloat16
MAX_LEN="${MAX_LEN:-8192}"                 # the same as Llama's
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"  # the parser vLLM's recipe gives for Qwen3.5
EXPECTED_VLLM="${EXPECTED_VLLM:-0.35.0}"   # the version Llama's run used (docs/llama_server.md)
PYTHON="${PYTHON:-python}"
# The tasks send text only, so the model's image part gets no inputs. On a T4 this frees the GPU
# memory that the linear-attention cache needs: with image inputs on, vLLM 0.35.0 stops at start
# with "max_num_seqs (256) exceeds available Mamba cache blocks (192)". The reported run used it.
NO_IMAGES='{"image": 0, "video": 0}'

VLLM_VERSION="$("${PYTHON}" -c 'import vllm; print(vllm.__version__)')"
VLLM_VERSION="${VLLM_VERSION%%+*}"  # drop a local build suffix such as +cu124
if [[ "${VLLM_VERSION}" != "${EXPECTED_VLLM}" ]]; then
  echo "Warning: vLLM ${VLLM_VERSION} is installed, but Llama's run used ${EXPECTED_VLLM}." >&2
fi

echo "Serving ${MODEL} @ ${REVISION:0:12} on port ${PORT}: vLLM ${VLLM_VERSION}, ${DTYPE}," \
  "max ${MAX_LEN} tokens, parser ${TOOL_PARSER}, no image inputs"

# The `vllm` command is a shortcut for this module. Some installs (Colab's among them) have the
# package without the command on the PATH, so fall back to running the module directly.
if command -v vllm >/dev/null 2>&1; then
  VLLM=(vllm)
else
  VLLM=("${PYTHON}" -m vllm.entrypoints.cli.main)
fi

exec "${VLLM[@]}" serve "${MODEL}" \
  --revision "${REVISION}" \
  --tokenizer-revision "${REVISION}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_LEN}" \
  --enable-auto-tool-choice \
  --tool-call-parser "${TOOL_PARSER}" \
  --limit-mm-per-prompt "${NO_IMAGES}" \
  --seed 0 \
  "$@"
