"""Print the measures of arl.experiments.analysis for saved runs, per model and condition.

    uv run python scripts/analyze_runs.py results/final results/stale-schema

For each run: trials, success, format-free success, trials with an old parameter name, the
retries and what they fixed, and the mean tokens per trial, as a Markdown table. Calls no
model: it reads the saved traces and scores (score a run first with scripts/score_run.py).
The tasks file is the one named in the run's metadata.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from arl.data.loader import PROJECT_ROOT
from arl.data.tasks import load_tasks
from arl.experiments.analysis import summarize, to_markdown
from arl.storage.repository import ResultsRepository

DEFAULT_TASKS = PROJECT_ROOT / "data" / "tasks_final.jsonl"


def tasks_file(repository: ResultsRepository, models: list[str]) -> Path:
    """The tasks file the run used, from its metadata; the final tasks if none names one."""
    for model in models:
        name = repository.read_meta(model).get("config", {}).get("tasks_file")
        if name:
            path = Path(name)
            return path if path.is_absolute() else PROJECT_ROOT / path
    return DEFAULT_TASKS


def main(argv: list[str] | None = None) -> int:
    """Print one table per run. Returns 1 if a run has no traces or no scores."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, such as results/final")
    args = parser.parse_args(argv)
    for run_dir in args.runs:
        repository = ResultsRepository(run_dir)
        records, scores = repository.load_traces(), repository.load_scores()
        if not records or not scores:
            print(f"{run_dir}: no traces or no scores; score it with scripts/score_run.py")
            return 1
        models = sorted({record.model for record in records})
        tasks = {task.task_id: task for task in load_tasks(tasks_file(repository, models))}
        print(f"\n## {run_dir}\n\n{to_markdown(summarize(records, scores, tasks))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
