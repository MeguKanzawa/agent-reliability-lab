# Running Qwen3.5-4B for the experiments

Person B runs Qwen3.5-4B with vLLM on a GPU and points the project at it with `QWEN_BASE_URL`. The adapter (`src/arl/models/qwen_adapter.py`) needs only an OpenAI-compatible `/v1` endpoint with tool calling switched on.

Whatever machine you use, check the server with one real call before any run:

```bash
uv run python scripts/smoke_test.py --model qwen3.5-4b
```

It should print a parsed tool call, such as `tool call: get_invoice({"invoice_number": "559790"})`. Add `--record tests/fixtures/qwen_responses/live_tool_call.json` to save the real reply, so the parsing tests also run on one.

## Option 1: the course GPU cluster

1. Get a GPU session (on Slurm, something like `srun --gres=gpu:1 --pty bash`).
2. Install vLLM in its own environment, not in this project's: `python -m venv ~/vllm && source ~/vllm/bin/activate && pip install vllm`.
3. Clone the repo there and start the server: `bash scripts/serve_qwen.sh`. The first start downloads the weights. Wait for `Application startup complete`.
4. On your laptop, open a tunnel: `ssh -N -L 8000:<gpu-node>:8000 <you>@<cluster-login-host>`.
5. In `.env`: `QWEN_BASE_URL=http://localhost:8000/v1` and `QWEN_API_KEY=EMPTY`.
6. Run the smoke test, then the experiment from your laptop:

```bash
uv run python scripts/run_experiment.py configs/pilot.toml --model qwen3.5-4b
```

If the server or the tunnel goes down mid-run, each trial is tried 3 times and then saved as INFRA. After 3 INFRA trials in a row, the run stops with exit code 1 instead of burning through the plan. Fix the server, delete nothing, and run the same command again: finished trials are skipped, and the trials saved as INFRA run again.

## Option 2: Google Colab (GPU runtime)

Run everything inside Colab, so no tunnel is needed. T4 GPUs have no bfloat16, so use `DTYPE=half` there. If vLLM cannot run the model on a T4, switch the runtime to an L4 or A100.

```bash
!pip install -q vllm
!git clone https://github.com/MeguKanzawa/agent-reliability-lab
!cd agent-reliability-lab && DTYPE=half nohup bash scripts/serve_qwen.sh > vllm.log 2>&1 &
!curl -LsSf https://astral.sh/uv/install.sh | sh
!cd agent-reliability-lab && ~/.local/bin/uv sync && ~/.local/bin/uv run python scripts/download_data.py
# wait until vllm.log shows "Application startup complete", then:
!cd agent-reliability-lab && QWEN_BASE_URL=http://localhost:8000/v1 ~/.local/bin/uv run python scripts/smoke_test.py --model qwen3.5-4b
!cd agent-reliability-lab && QWEN_BASE_URL=http://localhost:8000/v1 ~/.local/bin/uv run python scripts/run_experiment.py configs/pilot.toml --model qwen3.5-4b
```

Colab sessions end without warning. Download `results/scratch/pilot/qwen3.5-4b.jsonl` (or `results/final/` for the full run) often. In a new session, copy the file back to the same path and run the same command; it resumes.

## Option 3: your laptop, for development only

LM Studio and Ollama serve quantized builds of Qwen with an OpenAI-compatible API, which is enough to try prompts. Their weights differ from the full-precision model, so never use them for reported results. To use one, set `QWEN_BASE_URL` (Ollama: `http://localhost:11434/v1`, LM Studio: `http://localhost:1234/v1`), copy `configs/models.toml`, change `model_id` to the local model's name, and pass the copy with `--models-file`.

## Keep these fixed from the pilot to the full run

Write them in the README's results section, so the run can be reproduced:

- the model revision (pass `--revision <commit>` to `serve_qwen.sh`)
- vLLM's version, the tool-call parser, `--max-model-len` and `--dtype`
- `enable_thinking` in `configs/models.toml` (off by default)

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `InfraError: APIConnectionError` | The server is not up, or the tunnel dropped. |
| 400 error about auto tool choice | The server was started without `--enable-auto-tool-choice`. |
| Final answers that start with `<tool_call>` | The tool-call parser does not match the model's format. Check the vLLM recipe for Qwen3.5. |
| Many `max_steps` trials | The model loops on tool calls. Read a few traces in the app's trace explorer. |
