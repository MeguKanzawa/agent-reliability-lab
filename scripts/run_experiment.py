"""Run an experiment config. Resumable: saved trials are skipped.

    uv run python scripts/run_experiment.py configs/pilot.toml --model qwen3.5-4b
    uv run python scripts/run_experiment.py configs/full.toml --model llama3.2-3b --limit 10
    uv run python scripts/run_experiment.py configs/full.toml --dry-run

Each person runs only their own model (--model), which writes its own file
(<output_dir>/<model>.jsonl), so the two of you never edit the same file. Re-running the same
command after a crash or Ctrl-C picks up where it stopped. Keys and server URLs come from .env.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from arl.data.tasks import load_tasks
from arl.experiments.config import MODELS_FILE, build_adapter, load_config, load_models
from arl.experiments.controller import ExperimentController, handlers_for
from arl.storage.repository import ResultsRepository


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="a run config, such as configs/pilot.toml")
    parser.add_argument(
        "--model", action="append", help="run only this model (repeatable; default: all)"
    )
    parser.add_argument("--limit", type=int, help="run at most this many trials, then stop")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; call no model")
    parser.add_argument("--output-dir", type=Path, help="override the config's output_dir")
    parser.add_argument("--models-file", type=Path, default=MODELS_FILE, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def print_progress(controller: ExperimentController, models: list[str]) -> None:
    """Print, per model, the planned trials per condition and how many are done and left."""
    table = controller.progress(models)
    columns = [*controller.config.conditions, "done", "left"]
    print(f"{'model':<14}" + "".join(f"{c:>10}" for c in columns))
    for model, row in table.items():
        print(f"{model:<14}" + "".join(f"{row[c]:>10}" for c in columns))


def main(argv: list[str] | None = None) -> int:
    """Run the config's trials, or with --dry-run only show the plan.

    Returns 0, or 1 if the tasks file or a model's adapter is missing, or the run stopped early.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    load_dotenv()

    config = load_config(args.config)
    if args.output_dir is not None:
        config = config.model_copy(update={"output_dir": args.output_dir})
    models = args.model or config.models
    if not config.tasks_file.exists():
        print(f"{config.tasks_file} does not exist yet; build it with scripts/build_tasks.py")
        return 1
    tasks = load_tasks(config.tasks_file)
    repository = ResultsRepository(config.output_dir)

    if args.dry_run:
        controller = ExperimentController(config, tasks, {}, {}, repository)
        total = len(controller.plan(models))
        print(f"Run {config.name!r}: {total} trials for {', '.join(models)} -> {config.output_dir}")
        print_progress(controller, models)
        return 0

    catalog = load_models(args.models_file)
    adapters = {}
    for model in models:
        try:
            adapters[model] = build_adapter(model, catalog[model])
        except RuntimeError as err:  # its adapter module is not written yet
            others = " ".join(f"--model {m}" for m in models if m != model)
            hint = f" To run the other models now, add: {others}" if others else ""
            print(f"Cannot run {model}: {err}.{hint}")
            return 1
    controller = ExperimentController(config, tasks, adapters, handlers_for(config), repository)
    summary = controller.run(models, limit=args.limit)
    print(summary)
    print_progress(controller, models)
    return 1 if summary.stopped_early else 0


if __name__ == "__main__":
    sys.exit(main())
