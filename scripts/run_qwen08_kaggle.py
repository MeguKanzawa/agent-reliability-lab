"""Qwen3.5-0.8B's full run for Agent Reliability Lab, as a Kaggle script on a T4 GPU.

A copy of scripts/run_qwen_kaggle.py (Qwen3.5-4B's run) with only the model changed: the same
vLLM 0.35.0, server settings, prompt, tools, tasks and seed. The code is main at af317fe. The
0.8B is not in configs/ there yet, so this script adds it (a copy of the 4B entry with the model
id changed) and saves that change as config_patch.diff. Leaves in /kaggle/working:

    final/qwen3.5-0.8b.jsonl, final/qwen3.5-0.8b.meta.json   the run
    live_tool_call.json                                       one raw reply
    config_patch.diff                                         the config entry this run added
    vllm.log                                              the server log that served the run
    gpu.txt                                               the GPU and driver (nvidia-smi)

Needs Internet on and the T4 accelerator: vLLM cannot run on a P100.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

REPO = "https://github.com/MeguKanzawa/agent-reliability-lab"
COMMIT = "af317fee6e590e7993f5fd05bcc1f2e30dcef2a2"  # main after PR #29, the scored 900 trials
MODEL = "qwen3.5-0.8b"  # the name in configs and results
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"  # exact weights, 2026-03-02, as for the 4B
CODE = Path("/tmp/agent-reliability-lab")  # outside /kaggle/working: only results are kept
OUT = Path("/kaggle/working")
SERVER = "http://localhost:8000/v1"
PYTHON = sys.executable  # vLLM goes into this Python, and the server runs with it
ENV = {
    **os.environ,
    "PATH": f"{Path(PYTHON).parent}:{os.environ.get('PATH', '')}",
    "PYTHON": PYTHON,  # read by scripts/serve_qwen.sh
    "MODEL": MODEL_ID,  # read by scripts/serve_qwen.sh
    "REVISION": REVISION,  # read by scripts/serve_qwen.sh
    "QWEN_BASE_URL": SERVER,
    "QWEN_API_KEY": "EMPTY",
    "CUDA_VISIBLE_DEVICES": "0",  # "T4 x2": one T4, like Llama's run
}
GPU_CHECK = (
    "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda); "
    "torch.zeros(1).cuda(); print('GPU ok:', torch.cuda.get_device_name(0))"
)
# Server settings, tried in order. The first is what served the 4B run: serve_qwen.sh on main
# now turns image inputs off itself, at max 8192 tokens. The second is the documented fix for
# running out of GPU memory at start (docs/qwen_server.md); it does not change text replies.
SETTINGS = [
    ("no image inputs, max 8192 tokens (as the 4B run)", {}, []),
    ("no image inputs, max 4096 tokens", {"MAX_LEN": "4096"}, []),
]
# The catalog entry for the 0.8B: the 4B entry with the model id changed.
ENTRY = """
["qwen3.5-0.8b"]
adapter = "qwen"                 # src/arl/models/qwen_adapter.py, as for Qwen3.5-4B
model_id = "Qwen/Qwen3.5-0.8B"   # the model name the vLLM server serves
base_url_env = "QWEN_BASE_URL"
api_key_env = "QWEN_API_KEY"
timeout_s = 120
# No usd_per_mtok: self-hosted, so cost_usd is null, as for Qwen3.5-4B.

["qwen3.5-0.8b".options]
enable_thinking = false          # the same as Qwen3.5-4B
"""
OLD_MODELS = 'models = ["qwen3.5-4b", "llama3.2-3b", "fable-5.2"]'
NEW_MODELS = 'models = ["qwen3.5-4b", "llama3.2-3b", "fable-5.2", "qwen3.5-0.8b"]'


def run(cmd: str, cwd: Path | None = None, check: bool = True) -> int:
    """Run a shell command, printing its output as it comes."""
    print(f"\n$ {cmd}", flush=True)
    with subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
    if check and process.returncode:
        sys.exit(f"Failed with exit code {process.returncode}: {cmd}")
    return process.returncode


def tail(path: Path, lines: int = 40) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def server_ready() -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER}/models", timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


def stop(server: subprocess.Popen) -> None:
    """Stop the server and every process it started: vLLM runs its engine in a child process,
    which would otherwise keep the GPU memory the next try needs."""
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait()
    time.sleep(10)  # let the GPU memory be freed


def start_server() -> subprocess.Popen:
    """Start vLLM with the first settings that come up; exit if none do."""
    log_path = OUT / "vllm.log"
    for n, (name, env, args) in enumerate(SETTINGS, start=1):
        print(f"\nStarting the server, try {n}: {name}", flush=True)
        log = log_path.open("w")
        server = subprocess.Popen(
            ["bash", "scripts/serve_qwen.sh", *args],
            cwd=CODE,
            env={**ENV, **env},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group, so stop() reaches its children
        )
        start = time.time()
        while server.poll() is None and time.time() - start < 30 * 60:
            if server_ready():
                print(f"Server up after {time.time() - start:.0f} s with: {name}", flush=True)
                with log_path.open("a") as note:
                    note.write(f"\n[run_qwen_kaggle] server settings: {name}\n")
                return server
            time.sleep(15)
        stop(server)
        log.close()
        (OUT / f"vllm_try{n}.log").write_text(log_path.read_text(errors="replace"))
        print(f"The server did not come up ({name}). Last log lines:\n{tail(log_path)}", flush=True)
    sys.exit("The server did not start with any settings; see vllm_try*.log")


def patch_configs(code: Path) -> None:
    """Add the 0.8B to the model catalog and to the full run's model list."""
    catalog = code / "configs" / "models.toml"
    if f'["{MODEL}"]' not in catalog.read_text():
        catalog.write_text(catalog.read_text().rstrip("\n") + "\n" + ENTRY)
    full = code / "configs" / "full.toml"
    text = full.read_text()
    if NEW_MODELS not in text:
        if OLD_MODELS not in text:
            sys.exit("configs/full.toml does not have the expected model list")
        full.write_text(text.replace(OLD_MODELS, NEW_MODELS))


def main() -> None:
    run(f"nvidia-smi | tee {OUT / 'gpu.txt'}")  # the GPU and driver, for the report
    gpus = subprocess.run(
        "nvidia-smi --query-gpu=name --format=csv,noheader",
        shell=True,
        check=False,
        capture_output=True,
        text=True,
    ).stdout
    if "T4" not in gpus:
        sys.exit(f"Expected a T4 GPU, got {gpus.strip()!r}: push with --accelerator NvidiaTeslaT4")

    run(f"{PYTHON} -m pip install -q uv")
    # The same install as the Colab steps (docs/qwen_server.md), aimed at this exact Python.
    install = f"{PYTHON} -m uv pip install --python {PYTHON} --break-system-packages vllm==0.35.0"
    if run(install, check=False):  # the slow step
        run(f"{PYTHON} -m pip install vllm==0.35.0")
    run(f"{PYTHON} -c 'import vllm; print(\"vLLM\", vllm.__version__)'")
    if run(f'{PYTHON} -c "{GPU_CHECK}"', check=False):
        sys.exit("torch cannot use the GPU (see above): the driver may be too old for vLLM 0.35.0")

    run(f"git clone -q {REPO} {CODE}")
    run(f"git checkout -q {COMMIT}", cwd=CODE)
    run(f"{PYTHON} -m uv sync --locked", cwd=CODE)  # the project's own env, apart from vLLM's
    run(f"{PYTHON} -m uv run python scripts/download_data.py", cwd=CODE)
    patch_configs(CODE)
    run(f"git diff | tee {OUT / 'config_patch.diff'}", CODE)

    server = start_server()
    record = OUT / "live_tool_call.json"
    smoke = f"{PYTHON} -m uv run python scripts/smoke_test.py --model {MODEL} --record {record}"
    if run(smoke, CODE, check=False):
        # Not fatal here: this small model is what is being measured. The traces keep its raw
        # replies, so a parser problem can still be told apart from the model's own mistakes.
        print(tail(OUT / "vllm.log"), flush=True)
        print("Warning: the smoke test got no parsed tool call; running anyway", flush=True)

    command = (
        f"{PYTHON} -m uv run python scripts/run_experiment.py configs/full.toml --model {MODEL} "
        f"--output-dir {OUT / 'final'}"
    )
    for attempt in range(1, 4):
        if run(command, CODE, check=False) == 0:
            break
        if server.poll() is not None:
            print(tail(OUT / "vllm.log"), flush=True)
            sys.exit("The server stopped during the run")
        print(f"The run stopped early (try {attempt}); running it again skips finished trials")
        time.sleep(60)
    else:
        sys.exit("The run kept stopping early; see vllm.log")

    rows = [json.loads(line) for line in (OUT / "final" / f"{MODEL}.jsonl").open()]
    print(f"\n{len(rows)} trace lines:", dict(Counter(row["stop_reason"] for row in rows)))
    stop(server)


if __name__ == "__main__":
    main()
