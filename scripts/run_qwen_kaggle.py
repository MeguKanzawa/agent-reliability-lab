"""Qwen3.5-4B's full run for Agent Reliability Lab, as a Kaggle script on a T4 GPU.

Kaggle runs this file top to bottom (`kaggle kernels push --accelerator NvidiaTeslaT4`). It
serves Qwen with vLLM the way Llama's Colab run was served (docs/qwen_server.md: the same vLLM
version, pinned weights and settings), runs the 300 trials, and leaves in /kaggle/working:

    final/qwen3.5-4b.jsonl, final/qwen3.5-4b.meta.json   the run
    live_tool_call.json                                   one raw reply, for the tests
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
COMMIT = "dfddf2655e5e3f4a00f9f0c95ca5ae6a66b20924"  # main after PR #25, the Qwen serving setup
CODE = Path("/tmp/agent-reliability-lab")  # outside /kaggle/working: only results are kept
OUT = Path("/kaggle/working")
SERVER = "http://localhost:8000/v1"
PYTHON = sys.executable  # vLLM goes into this Python, and the server runs with it
ENV = {
    **os.environ,
    "PATH": f"{Path(PYTHON).parent}:{os.environ.get('PATH', '')}",
    "PYTHON": PYTHON,  # read by scripts/serve_qwen.sh
    "QWEN_BASE_URL": SERVER,
    "QWEN_API_KEY": "EMPTY",
    "CUDA_VISIBLE_DEVICES": "0",  # "T4 x2": one T4, like Llama's run
}
GPU_CHECK = (
    "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda); "
    "torch.zeros(1).cuda(); print('GPU ok:', torch.cuda.get_device_name(0))"
)
# Server settings, tried in order. The first is the reported default. The others are the
# documented fixes for running out of GPU memory at start (docs/qwen_server.md); neither
# changes the model's text replies.
NO_IMAGES = ["--limit-mm-per-prompt", '{"image": 0, "video": 0}']
SETTINGS = [
    ("default", {}, []),
    ("no image inputs", {}, NO_IMAGES),
    ("no image inputs, max 4096 tokens", {"MAX_LEN": "4096"}, NO_IMAGES),
]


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

    server = start_server()
    record = OUT / "live_tool_call.json"
    smoke = f"{PYTHON} -m uv run python scripts/smoke_test.py --model qwen3.5-4b --record {record}"
    if run(smoke, CODE, check=False):
        print(tail(OUT / "vllm.log"), flush=True)
        sys.exit("The smoke test got no parsed tool call, so the run would mean nothing")

    command = (
        f"{PYTHON} -m uv run python scripts/run_experiment.py configs/full.toml --model qwen3.5-4b "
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

    rows = [json.loads(line) for line in (OUT / "final" / "qwen3.5-4b.jsonl").open()]
    print(f"\n{len(rows)} trace lines:", dict(Counter(row["stop_reason"] for row in rows)))
    stop(server)


if __name__ == "__main__":
    main()
