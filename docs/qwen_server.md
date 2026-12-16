# Running Qwen3.5-4B for the experiments

The project runs [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) with vLLM and points the project at it with `QWEN_BASE_URL`. It is served the same way as Llama (`docs/llama_server.md`): open weights, self-hosted, no API key and no bill. The weights are not gated, so no Hugging Face token is needed. The adapter is `src/arl/models/qwen_adapter.py`.

## Google Colab: what the reported run uses

Llama's full run was made on a free Colab T4 (`docs/llama_server.md`). Qwen's run uses the same steps, the same vLLM version and the same settings, so the two models are served alike. Use a T4 too: time per task is only comparable between models run on the same kind of GPU.

Open <https://colab.research.google.com>, then **Runtime → Change runtime type → T4 GPU**.

Cells 1a to 1d install everything. Run them one at a time: each prints its progress, and 1b is
the slow one (vLLM brings its own PyTorch and CUDA libraries, several GB; expect several
minutes).

```bash
# Cell 1a: uv, a fast installer (as root, Colab puts it in /usr/local/bin, on the PATH)
!curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# Cell 1b: vLLM into Colab's Python, the same version as Llama's run (the slow step)
!uv pip install --system vllm==0.35.0
```

```bash
# Cell 1c: did it work? Should print 0.35.0
!python -c "import vllm; print(vllm.__version__)"
```

Warnings in 1b about other Colab packages (such as torchvision) needing a different torch can
be ignored: as long as 1c prints the version, vLLM works.

```bash
# Cell 1d: the repo (cloned once, updated after), the project's own environment and the data
%cd /content
![ -d agent-reliability-lab ] || git clone https://github.com/MeguKanzawa/agent-reliability-lab
%cd /content/agent-reliability-lab
!git pull
!uv sync
!uv run python scripts/download_data.py
```

```bash
# Cell 2: start the server in the background, unless one is already running
# (the first start downloads about 9.3 GB of weights)
!pgrep -f "[s]erve Qwen/Qwen3.5-4B" > /dev/null && echo "Server already running" || (nohup bash scripts/serve_qwen.sh > vllm.log 2>&1 &)
```

Run `!tail -n 15 vllm.log` every minute or so until it shows `Application startup complete`. Start the server once per session: a second copy cannot get the GPU memory the first one holds.

```bash
# Cell 3: one real call, saved so the tests also parse a real Qwen reply
!QWEN_BASE_URL=http://localhost:8000/v1 QWEN_API_KEY=EMPTY uv run python scripts/smoke_test.py --model qwen3.5-4b --record /content/live_tool_call.json
```

It should print a parsed tool call, such as `tool call: get_invoice({"invoice_number": "..."})`. Download `/content/live_tool_call.json` from the Files panel: it becomes `tests/fixtures/qwen_responses/live_tool_call.json`.

```python
# Cell 4: write results straight to Google Drive, so a dropped session loses nothing
from google.colab import drive

drive.mount("/content/drive")
```

```bash
# Cell 5: the full run, 300 trials
!QWEN_BASE_URL=http://localhost:8000/v1 QWEN_API_KEY=EMPTY uv run python scripts/run_experiment.py configs/full.toml --model qwen3.5-4b --output-dir /content/drive/MyDrive/arl/final
```

If the session ends, start a new one, run cells 1a to 4 and cell 5 again: finished trials are skipped, and trials saved as INFRA run again. After 3 INFRA trials in a row the run stops with exit code 1 instead of using up the plan: check `vllm.log`, then run cell 5 again.

When it is done, download `qwen3.5-4b.jsonl` and `qwen3.5-4b.meta.json` from `MyDrive/arl/final` into `results/final/`, next to Llama's files. Then grade both models:

```bash
uv run python scripts/score_run.py results/final
```

## The course GPU cluster

1. Get a GPU session (on Slurm, something like `srun --gres=gpu:1 --pty bash`).
2. Install vLLM in its own environment, not in this project's: `python -m venv ~/vllm && source ~/vllm/bin/activate && pip install vllm==0.35.0`.
3. Clone the repo there and start the server: `bash scripts/serve_qwen.sh`. The first start downloads the weights. Wait for `Application startup complete`.
4. On your laptop, open a tunnel: `ssh -N -L 8000:<gpu-node>:8000 <you>@<cluster-login-host>`.
5. In `.env`: `QWEN_BASE_URL=http://localhost:8000/v1` and `QWEN_API_KEY=EMPTY`.
6. Run the smoke test (`uv run python scripts/smoke_test.py --model qwen3.5-4b`), then the experiment from your laptop:

```bash
uv run python scripts/run_experiment.py configs/full.toml --model qwen3.5-4b
```

The cluster's GPU is probably not a T4, so time per task is then not comparable with Llama's: say so with the results.

## Your laptop, for development only

LM Studio and Ollama serve quantized builds of Qwen with an OpenAI-compatible API, which is enough to try prompts. Their weights differ from the full-precision model, so never use them for reported results. To use one, set `QWEN_BASE_URL` (Ollama: `http://localhost:11434/v1`, LM Studio: `http://localhost:1234/v1`), copy `configs/models.toml`, change `model_id` to the local model's name, and pass the copy with `--models-file`.

## Keep these fixed for the whole run

Report them in the README's results section. `serve_qwen.sh` sets them all and prints them at start:

- the model revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (2026-03-02)
- vLLM 0.35.0 and the `qwen3_coder` tool-call parser
- `--dtype half`, `--max-model-len 8192`, `--seed 0`: the same as Llama's
- `enable_thinking = false` in `configs/models.toml`
- the GPU (a T4, like Llama's run)

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Cell 1b runs for minutes with little output | Normal: it downloads several GB. The disk bar under Colab's RAM/Disk indicator (top right) should be rising. |
| `Engine core initialization failed` | Usually a second server was started while one was running. Stop them all with `!pkill -f "[s]erve Qwen/Qwen3.5-4B"`, check `!nvidia-smi` shows no processes, then run cell 2 once. Otherwise `!grep -n -i -E "error\|memory\|cuda" vllm.log` shows the root cause. |
| CUDA out of memory | Qwen3.5-4B also contains an image model. Try `MAX_LEN=4096 bash scripts/serve_qwen.sh`, or leave out image inputs with `bash scripts/serve_qwen.sh --limit-mm-per-prompt '{"image": 0, "video": 0}'`, and report the change. |
| vLLM cannot run the model on a T4 | Switch the runtime to an L4, and report that time per task is then not comparable with Llama's. |
| `Bfloat16 is only supported on GPUs with compute capability of at least 8.0` | `DTYPE` was overridden; the script's default `half` works on a T4. |
| `No CUDA GPUs are available` | The runtime is not a GPU runtime. |
| `InfraError: APIConnectionError` | The server is not up yet, it stopped, or the tunnel dropped: check `vllm.log`. |
| 400 error about auto tool choice | The server was started without `--enable-auto-tool-choice`. |
| Final answers that start with `<tool_call>` | The tool-call parser does not match the model's format. Check the vLLM recipe for Qwen3.5. |
| Many `max_steps` trials | The model loops on tool calls. Read a few traces in the app's trace explorer. |
