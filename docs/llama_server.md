# Running Llama 3.2 3B Instruct for the experiments

The project runs [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) with vLLM on a free Colab T4 and points the project at it with `LLAMA_BASE_URL`. It is set up the same way as Qwen (`docs/qwen_server.md`): open weights, self-hosted, no API key and no bill. The adapter is `src/arl/models/llama_adapter.py`.

## 1. Get access to the weights (once)

The model is free under the [Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/main/LICENSE.txt), but gated: Meta approves each request by hand.

1. Make a Hugging Face account: <https://huggingface.co/join>.
2. On the [model page](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), fill in the form and accept the license. [Gated repos](https://huggingface.co/settings/gated-repos) shows when you are approved.
3. Create a **Read** token at <https://huggingface.co/settings/tokens>. Treat it like a password: it goes in Colab's Secrets panel, never in the repo, `.env.example` or a notebook cell.

## 2. Start the server on Colab (each session)

Open <https://colab.research.google.com>, then **Runtime → Change runtime type → T4 GPU**. In the **Secrets** panel (key icon), add `HF_TOKEN` with your token and turn on notebook access.

```python
# Cell 1: hand the token to the shell commands below
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

Cells 2a to 2d install everything. Run them one at a time: each prints its progress, and 2b is
the slow one (vLLM brings its own PyTorch and CUDA libraries, several GB; expect several
minutes).

```bash
# Cell 2a: uv, a fast installer (as root, Colab puts it in /usr/local/bin, on the PATH)
!curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# Cell 2b: vLLM into Colab's Python (the slow step)
!uv pip install --system vllm==0.35.0
```

```bash
# Cell 2c: did it work? Should print 0.35.0
!python -c "import vllm; print(vllm.__version__)"
```

Warnings in 2b about other Colab packages (such as torchvision) needing a different torch can
be ignored: as long as 2c prints the version, vLLM works.

```bash
# Cell 2d: the repo (cloned once, updated after), the project's own environment and the data
%cd /content
![ -d agent-reliability-lab ] || git clone https://github.com/MeguKanzawa/agent-reliability-lab
%cd /content/agent-reliability-lab
!git pull
!uv sync
!uv run python scripts/download_data.py
```

```bash
# Cell 3: start the server in the background, unless one is already running
# (the first start downloads about 6.5 GB)
!pgrep -f "[e]ntrypoints.cli.main" > /dev/null && echo "Server already running" || (nohup bash scripts/serve_llama.sh > vllm.log 2>&1 &)
```

Run `!tail -n 15 vllm.log` every minute or so until it shows `Application startup complete`. Start the server once per session: a second copy cannot get the GPU memory the first one holds.

## 3. Check it with one call

```bash
!LLAMA_BASE_URL=http://localhost:8001/v1 LLAMA_API_KEY=EMPTY uv run python scripts/smoke_test.py --model llama3.2-3b --record /content/live_tool_call.json
```

It should print a parsed tool call, such as `tool call: get_invoice({"invoice_number": "..."})`. Download `/content/live_tool_call.json` from the Files panel and commit it as `tests/fixtures/llama_responses/live_tool_call.json`: `tests/test_llama_adapter.py` then also parses a real reply.

## 4. Run the experiments

Write results straight to Google Drive, so a dropped session loses nothing:

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
!LLAMA_BASE_URL=http://localhost:8001/v1 LLAMA_API_KEY=EMPTY uv run python scripts/run_experiment.py configs/pilot.toml --model llama3.2-3b --output-dir /content/drive/MyDrive/arl/pilot
```

If the session ends, start a new one, run cells 1 to 3 and the same command again: finished trials are skipped and INFRA trials run again. The full run is the same with `configs/full.toml` and `--output-dir /content/drive/MyDrive/arl/final`. When it is done, copy `llama3.2-3b.jsonl` into `results/final/` next to Qwen's file, then run `scripts/score_run.py results/final`.

## Why the adapter differs from Qwen's

`LlamaAdapter` extends `QwenAdapter`, so the request settings, the parsing and the infra-error rules are the same for both models. Two differences come from Meta's chat template, which `serve_llama.sh` passes to vLLM:

- The template accepts one tool call per assistant message and raises an error on more. When Llama calls two tools in one turn, the adapter sends that turn back as two single-call steps, each followed by its result.
- The template writes today's date into the system prompt. The adapter fixes it (`26 Jul 2024`, the template's own fallback), so the prompt is the same on every day of the run.

As with Qwen, a tool call the parser cannot read stays as text in the answer, so the trace shows what the model tried to send.

## Keep these fixed from the pilot to the full run

Report them in the README's results section. `serve_llama.sh` sets them all and prints them at start:

- the model revision `0cb88a4f764b7a12671c53f0838cd831a0843b95`
- vLLM 0.35.0, the `llama3_json` parser and the `tool_chat_template_llama3.2_json.jinja` template from the same vLLM version
- `--dtype half`, `--max-model-len 8192`, `--seed 0`
- the GPU (a T4). Latency is only comparable between models run on the same kind of GPU.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Cell 2b runs for minutes with little output | Normal: it downloads several GB. The disk bar under Colab's RAM/Disk indicator (top right) should be rising. |
| `Engine core initialization failed` | Usually a second server was started while one was running. Stop them all with `!pkill -f "[e]ntrypoints.cli.main"`, check `!nvidia-smi` shows no processes, then run cell 3 once. Otherwise `!grep -n -i -E "error\|memory\|cuda" vllm.log` shows the root cause. |
| `401` or `403`, "gated repo" | Access is not approved yet, or cell 1 was not run in this session. |
| `No Hugging Face token` | `HF_TOKEN` is not set: run cell 1. |
| `Bfloat16 is only supported on GPUs with compute capability of at least 8.0` | `DTYPE` was overridden; the script's default `half` works on a T4. |
| `No CUDA GPUs are available` | The runtime is not a GPU runtime. |
| CUDA out of memory | Start with `MAX_LEN=4096 bash scripts/serve_llama.sh`, and report the change. |
| `InfraError: APIConnectionError` | The server is not up yet, or it stopped: check `vllm.log`. |
| Answers that are raw JSON such as `{"name": "get_invoice", "parameters": ...}` | The parser did not read the call. Check that `vllm.log` names the chat template. If it does, the model wrote a malformed call, which counts against it. |
