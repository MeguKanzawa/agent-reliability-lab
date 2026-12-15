#!/usr/bin/env bash
# Start a vLLM server for Llama 3.2 3B Instruct (Person A's model). Run it on a GPU machine
# (a free Colab T4, or the course cluster) where vLLM is installed, not in this project's env.
# docs/llama_server.md has the full walkthrough.
#
#   bash scripts/serve_llama.sh                  # the settings the results are reported with
#   PORT=8002 bash scripts/serve_llama.sh        # any setting below can be overridden
#
# The weights are gated: HF_TOKEN must belong to a Hugging Face account that accepted Meta's
# license on https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct.
#
# Keep every setting the same from the pilot to the full run, and report them with the results.
set -euo pipefail

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
REVISION="${REVISION:-0cb88a4f764b7a12671c53f0838cd831a0843b95}"  # exact weights, 2024-10-24
PORT="${PORT:-8001}"                       # Qwen's server uses 8000
DTYPE="${DTYPE:-half}"                     # float16: T4 GPUs have no bfloat16
MAX_LEN="${MAX_LEN:-8192}"
TOOL_PARSER="${TOOL_PARSER:-llama3_json}"
TEMPLATE="${TEMPLATE:-tool_chat_template_llama3.2_json.jinja}"
EXPECTED_VLLM="${EXPECTED_VLLM:-0.35.0}"   # the version docs/llama_server.md installs
PYTHON="${PYTHON:-python}"

if [[ -z "${HF_TOKEN:-}" && ! -f "${HF_HOME:-${HOME}/.cache/huggingface}/token" ]]; then
  echo "No Hugging Face token: set HF_TOKEN or run 'huggingface-cli login' (docs/llama_server.md)." >&2
  exit 1
fi

VLLM_VERSION="$("${PYTHON}" -c 'import vllm; print(vllm.__version__)')"
VLLM_VERSION="${VLLM_VERSION%%+*}"  # drop a local build suffix such as +cu124
if [[ "${VLLM_VERSION}" != "${EXPECTED_VLLM}" ]]; then
  echo "Warning: vLLM ${VLLM_VERSION} is installed, but the results use ${EXPECTED_VLLM}." >&2
fi

# Meta's tool-calling chat template ships in vLLM's repo, not in the pip package: fetch the
# copy that matches the installed vLLM.
TEMPLATE_DIR="${TEMPLATE_DIR:-${HOME}/.cache/arl}"
TEMPLATE_PATH="${TEMPLATE_DIR}/v${VLLM_VERSION}-${TEMPLATE}"
if [[ ! -f "${TEMPLATE_PATH}" ]]; then
  mkdir -p "${TEMPLATE_DIR}"
  curl -fsSL -o "${TEMPLATE_PATH}" \
    "https://raw.githubusercontent.com/vllm-project/vllm/v${VLLM_VERSION}/examples/${TEMPLATE}"
fi

echo "Serving ${MODEL} @ ${REVISION:0:12} on port ${PORT}: vLLM ${VLLM_VERSION}, ${DTYPE}," \
  "max ${MAX_LEN} tokens, parser ${TOOL_PARSER}, template ${TEMPLATE}"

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
  --chat-template "${TEMPLATE_PATH}" \
  --seed 0 \
  "$@"
