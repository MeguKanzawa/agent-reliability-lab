"""Score a run: grade and classify every trial, and write scores.jsonl next to the traces.

    uv run python scripts/score_run.py results/scratch/pilot
    uv run python scripts/score_run.py results/final

The tasks come from the config whose `name` matches the traces' run_name, unless --tasks is
given. Traces are never changed, so re-running after a grader fix needs no model calls.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from arl.data.loader import PROJECT_ROOT
from arl.data.tasks import load_tasks
from arl.evaluation.scoring import (
    read_traces,
    score_traces,
    summarize,
    tasks_for_run,
    trace_files,
    write_scores,
)


def main() -> int:
    """Score the run folder given on the command line. Returns the exit code: 0 on success,
    1 if the folder mixes traces from more than one run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="folder holding the run's trace files")
    parser.add_argument("--tasks", type=Path, help="tasks file (default: from the run's config)")
    args = parser.parse_args()

    # Read every trace file of the run (one per model).
    files = trace_files(args.run_dir)
    traces = read_traces(files)
    # One folder must hold one run: the run name decides which tasks the traces are graded on.
    run_names = sorted({trace.run_name for trace in traces})
    if len(run_names) != 1:
        print(f"Expected one run in {args.run_dir}, found {run_names}", file=sys.stderr)
        return 1
    # An explicit --tasks file wins; otherwise the config with the run's name says which file.
    if args.tasks:
        tasks = load_tasks(args.tasks)
    else:
        tasks = tasks_for_run(run_names[0], PROJECT_ROOT / "configs")

    # Grade and classify each trial, then replace scores.jsonl next to the traces.
    scores = score_traces(traces, tasks)
    path = write_scores(scores, args.run_dir)

    # Trace lines can outnumber trials: INFRA re-runs add lines, and only the newest counts.
    print(f"Read {len(traces)} trace lines from {len(files)} files: {len(scores)} trials")
    for outcome, count in sorted(summarize(scores).items()):
        print(f"  {outcome:<14} {count:>5}")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
