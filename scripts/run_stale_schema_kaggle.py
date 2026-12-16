"""One model's stale-schema run (configs/stale-schema.toml), as a Kaggle script on a T4 GPU.

The same setup as the full runs (scripts/run_qwen_kaggle.py, scripts/run_qwen08_kaggle.py):
vLLM 0.35.0, scripts/serve_qwen.sh, the same pinned weights, prompt, tools, tasks and seed.
Only the config changes: in STRESS and RECOVERY the model is shown the v1 tools while v2 is
enforced. Set MODEL below before pushing; one job runs one model. Leaves in /kaggle/working:

    stale-schema/<model>.jsonl, stale-schema/<model>.meta.json   the run
    live_tool_call.json                                           one raw reply
    vllm.log                                                      the server log
    gpu.txt                                                       the GPU and driver
    weights_sha256.txt                                            Llama only: its weights

Llama 3.2 3B uses Kaggle's copy of Meta's weights: add the model source LLAMA_SOURCE to the job,
from an account that accepted Meta's license on Kaggle. It is served with the settings of
scripts/serve_llama.sh, but the command is built here, because that script needs a Hugging Face
token. weights_sha256.txt lets the copy be compared with the revision the full run pinned.

Needs Internet on and the T4 accelerator: vLLM cannot run on a P100.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

MODEL = "qwen3.5-4b"  # the model this job runs: a key of WEIGHTS
WEIGHTS = {  # model name in configs -> (Hugging Face id, exact weights, as in the full runs)
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "llama3.2-3b": ("meta-llama/Llama-3.2-3B-Instruct", None),  # Kaggle's copy: see above
}
LLAMA = "llama3.2-3b"
LLAMA_SOURCE = "metaresearch/llama-3.2/transformers/3b-instruct/1"
LLAMA_TEMPLATE = (  # Meta's tool-calling template, the copy serve_llama.sh fetches
    "https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/examples/"
    "tool_chat_template_llama3.2_json.jinja"
)
TEMPLATE_PATH = Path("/tmp/tool_chat_template_llama3.2_json.jinja")
REPO = "https://github.com/MeguKanzawa/agent-reliability-lab"
COMMIT = "fe022e02342f06cf07e99b0ac114a14fd931fab4"  # adds configs/stale-schema.toml
CONFIG = "configs/stale-schema.toml"
CODE = Path("/tmp/agent-reliability-lab")  # outside /kaggle/working: only results are kept
OUT = Path("/kaggle/working")
SERVER = f"http://localhost:{8001 if MODEL == LLAMA else 8000}/v1"  # as each serve script
PYTHON = sys.executable  # vLLM goes into this Python, and the server runs with it
MODEL_ID, REVISION = WEIGHTS[MODEL]
ENV = {
    **os.environ,
    "PATH": f"{Path(PYTHON).parent}:{os.environ.get('PATH', '')}",
    "PYTHON": PYTHON,  # read by scripts/serve_qwen.sh
    "MODEL": MODEL_ID,  # read by scripts/serve_qwen.sh
    "REVISION": REVISION or "",  # read by scripts/serve_qwen.sh
    "QWEN_BASE_URL": SERVER,
    "QWEN_API_KEY": "EMPTY",
    "LLAMA_BASE_URL": SERVER,
    "LLAMA_API_KEY": "EMPTY",
    "CUDA_VISIBLE_DEVICES": "0",  # "T4 x2": one T4, as in the full runs
}
GPU_CHECK = (
    "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda); "
    "torch.zeros(1).cuda(); print('GPU ok:', torch.cuda.get_device_name(0))"
)
# Server settings, tried in order, as in the full runs: the first served them; the second is
# the documented fix for running out of GPU memory at start (docs/qwen_server.md).
SETTINGS = [
    ("max 8192 tokens (as the full runs)", {}),
    ("max 4096 tokens", {"MAX_LEN": "4096"}),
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
    """The last lines of a log file."""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def server_ready() -> bool:
    """True once the vLLM server answers."""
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


def llama_weights() -> Path:
    """The folder of Kaggle's copy of the Llama weights, mounted from LLAMA_SOURCE."""
    folders = sorted({path.parent for path in Path("/kaggle/input").rglob("config.json")})
    llama = [folder for folder in folders if "llama" in str(folder).lower()]
    if not llama:
        sys.exit(f"No Llama weights in /kaggle/input: add the model source {LLAMA_SOURCE}")
    return llama[0]


def record_weights(folder: Path) -> None:
    """Write each weights file's SHA-256, git blob SHA-1 and size to weights_sha256.txt. Hugging
    Face hides the SHA-256 of gated weights but shows sizes and the git hashes of small files."""
    lines = [str(folder)]
    for path in sorted(p for p in folder.iterdir() if p.is_file()):
        size = path.stat().st_size
        sha256, git = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                sha256.update(chunk)
                git.update(chunk)
        lines.append(f"{sha256.hexdigest()}  {git.hexdigest()}  {size}  {path.name}")
    (OUT / "weights_sha256.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def server_command(settings: dict[str, str]) -> list[str]:
    """The command that starts vLLM for MODEL; `settings` may lower MAX_LEN."""
    if MODEL != LLAMA:
        return ["bash", "scripts/serve_qwen.sh"]  # reads MODEL, REVISION and MAX_LEN
    # serve_llama.sh's flags, with Kaggle's copy served under the name the Llama adapter asks for.
    return [
        *(PYTHON, "-m", "vllm.entrypoints.cli.main", "serve", str(llama_weights())),
        *("--served-model-name", MODEL_ID, "--port", "8001", "--dtype", "half"),
        *("--max-model-len", settings.get("MAX_LEN", "8192"), "--enable-auto-tool-choice"),
        *("--tool-call-parser", "llama3_json", "--chat-template", str(TEMPLATE_PATH)),
        *("--seed", "0"),
    ]


def start_server() -> subprocess.Popen:
    """Start vLLM with the first settings that come up; exit if none do."""
    log_path = OUT / "vllm.log"
    for n, (name, env) in enumerate(SETTINGS, start=1):
        print(f"\nStarting the server, try {n}: {name}", flush=True)
        log = log_path.open("w")
        server = subprocess.Popen(
            server_command(env),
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
                    note.write(f"\n[run_stale_schema_kaggle] server settings: {name}\n")
                return server
            time.sleep(15)
        stop(server)
        log.close()
        (OUT / f"vllm_try{n}.log").write_text(log_path.read_text(errors="replace"))
        print(f"The server did not come up ({name}). Last log lines:\n{tail(log_path)}", flush=True)
    sys.exit("The server did not start with any settings; see vllm_try*.log")


def main() -> None:
    """Install vLLM, serve MODEL, run its stale-schema trials and leave the results."""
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

    if MODEL == LLAMA:
        run(f"curl -fsSL -o {TEMPLATE_PATH} {LLAMA_TEMPLATE}")
        record_weights(llama_weights())
    server = start_server()
    record = OUT / "live_tool_call.json"
    smoke = f"{PYTHON} -m uv run python scripts/smoke_test.py --model {MODEL} --record {record}"
    if run(smoke, CODE, check=False):
        # Not fatal: a small model's own mistakes are what is measured, and the traces keep its
        # raw replies, so a parser problem can still be told apart from them.
        print(tail(OUT / "vllm.log"), flush=True)
        print("Warning: the smoke test got no parsed tool call; running anyway", flush=True)

    command = (
        f"{PYTHON} -m uv run python scripts/run_experiment.py {CONFIG} --model {MODEL} "
        f"--output-dir {OUT / 'stale-schema'}"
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

    rows = [json.loads(line) for line in (OUT / "stale-schema" / f"{MODEL}.jsonl").open()]
    print(f"\n{len(rows)} trace lines:", dict(Counter(row["stop_reason"] for row in rows)))
    stop(server)


if __name__ == "__main__":
    main()
