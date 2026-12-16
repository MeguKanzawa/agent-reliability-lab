"""Send one real request to a model and print the parsed reply. Costs one model call.

    uv run python scripts/smoke_test.py --model qwen3.5-4b
    uv run python scripts/smoke_test.py --model qwen3.5-4b --record live_tool_call.json

It asks the first sample task with the real system prompt and the v2 tools (as in STRESS).
The adapter works when this prints a parsed tool call; the exit code is then 0. --record
saves the raw reply, so parsing tests can run on a real response.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from arl.agents.tools import tool_specs
from arl.data.loader import PROJECT_ROOT
from arl.data.tasks import load_tasks
from arl.experiments.config import MODELS_FILE, build_adapter, load_models
from arl.experiments.perturb import PerturbationEngine
from arl.models.base import InfraError, system_message, user_message

SAMPLE_TASKS = PROJECT_ROOT / "tests" / "fixtures" / "tasks_sample.jsonl"


def main(argv: list[str] | None = None) -> int:
    """Send the request and print the reply.

    Returns 0 if a tool call came back, 2 if none did, and 1 if something failed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="a name from configs/models.toml")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="tools to show")
    parser.add_argument("--record", type=Path, help="save the raw reply to this JSON file")
    parser.add_argument("--models-file", type=Path, default=MODELS_FILE, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    load_dotenv()

    catalog = load_models(args.models_file)
    if args.model not in catalog:
        print(f"{args.model!r} is not in {args.models_file}; choose one of {sorted(catalog)}")
        return 1
    adapter = build_adapter(args.model, catalog[args.model])
    task = load_tasks(SAMPLE_TASKS)[0]
    setup = PerturbationEngine().apply("baseline")
    messages = [system_message(setup.system_prompt), user_message(task.prompt)]
    try:
        turn = adapter.complete(messages, tool_specs(args.version))
    except InfraError as error:
        print(f"Could not reach {args.model}: {error}. Is the server up? Is the URL in .env right?")
        return 1

    print(
        f"{adapter.model_id}: {turn.latency_s:.2f} s, {turn.input_tokens} tokens in, "
        f"{turn.output_tokens} out"
    )
    print(f"question: {task.prompt}")
    for call in turn.tool_calls:
        problem = f"   <- {call.parse_error}" if call.parse_error else ""
        print(f"tool call: {call.name}({json.dumps(call.arguments)}){problem}")
    if turn.text:
        print(f"text: {turn.text}")

    if args.record:
        raw = getattr(adapter, "last_response", None)
        if raw is None:
            print("This adapter does not keep the raw reply, so nothing was recorded.")
            return 1
        args.record.write_text(json.dumps(raw.model_dump(mode="json"), indent=2) + "\n")
        print(f"recorded the raw reply to {args.record}")

    if not turn.tool_calls:
        print("No tool call came back: check the server's tool-call parser (docs/qwen_server.md).")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
