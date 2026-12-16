"""Score a whole run: read its traces, score each trial, write scores.jsonl beside them.

A run folder holds one trace file per model (results/<run>/<model>.jsonl, written by the
controller) and, after scoring, scores.jsonl. Scoring never changes a trace, so it can be
re-run after a grader fix without calling any model.

When the controller re-runs a trial after an infra error, the trial has several trace lines;
only the newest one counts (latest_attempts says how newest is decided).
"""

from __future__ import annotations

import logging
import tomllib
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from arl.data.tasks import Task, load_tasks
from arl.evaluation.classifier import score_trial
from arl.storage.schema import SCORES_FILENAME, ScoreRecord, TraceRecord

# Module logger, so callers can turn this module's messages on or off on their own.
logger = logging.getLogger(__name__)


def trace_files(run_dir: Path) -> list[Path]:
    """The trace files in a run folder: every .jsonl except scores.jsonl.

    Raises FileNotFoundError if there are none, so a wrong folder name fails loudly instead of
    writing an empty scores file.
    """
    # Sorted, so traces are read in the same order on every machine.
    files = sorted(p for p in run_dir.glob("*.jsonl") if p.name != SCORES_FILENAME)
    if not files:
        raise FileNotFoundError(f"No trace files in {run_dir}")
    return files


def read_traces(paths: Iterable[Path]) -> list[TraceRecord]:
    """Every trace line in `paths`. Raises ValueError naming the file and line of a bad one."""
    traces = []
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():  # tolerate a trailing blank line
                continue
            try:
                traces.append(TraceRecord.from_json_line(line))
            except ValueError as err:
                raise ValueError(f"{path}, line {number}: {err}") from err
    return traces


def latest_attempts(traces: Iterable[TraceRecord]) -> list[TraceRecord]:
    """One trace per trial: the newest one, sorted by trial_id.

    Newest means the latest start time, then the highest attempt number. The start time
    comes first because a resumed run runs every trial saved as INFRA again, and its
    attempt count starts at 1 again: a trial that failed 3 times in one session and then
    succeeded in the next has an attempt-3 INFRA trace and a newer attempt-1 trace.
    """
    latest: dict[str, TraceRecord] = {}
    for trace in traces:
        kept = latest.get(trace.trial_id)
        # Two traces with the same start time and attempt would make "newest" ambiguous; that
        # only happens if a trace file was copied into the run twice, so it stops the scoring.
        if kept is not None and _newness(kept) == _newness(trace):
            raise ValueError(
                f"{trace.trial_id}: attempt {trace.attempt} started at {trace.started_at} "
                "appears twice"
            )
        # Keep the newer trace whatever order the files are read in.
        if kept is None or _newness(trace) > _newness(kept):
            latest[trace.trial_id] = trace
    return [latest[trial_id] for trial_id in sorted(latest)]


def _newness(trace: TraceRecord) -> tuple[datetime, int]:
    """The sort key for "newest": start time first, then attempt number (see latest_attempts).

    The time is parsed, not compared as text, so timestamps with different offsets still sort
    correctly.
    """
    return datetime.fromisoformat(trace.started_at), trace.attempt


def tasks_for_run(run_name: str, configs_dir: Path) -> list[Task]:
    """The tasks of the config whose `name` is `run_name` (e.g. "pilot" -> tasks_pilot.jsonl).

    The traces store only the run name, so the config is how scoring finds the tasks file.
    Raises LookupError if no config has that name.
    """
    for path in sorted(configs_dir.glob("*.toml")):
        config = tomllib.loads(path.read_text())
        if config.get("name") == run_name:
            # tasks_file is relative to the project root, the folder above configs/.
            return load_tasks(configs_dir.parent / config["tasks_file"])
    raise LookupError(f"No config in {configs_dir} has name = {run_name!r}")


def score_traces(traces: Iterable[TraceRecord], tasks: Iterable[Task]) -> list[ScoreRecord]:
    """Score the latest attempt of every trial. Raises LookupError for an unknown task_id."""
    by_id = {task.task_id: task for task in tasks}
    scores = []
    # Only the newest trace of each trial is scored, so INFRA re-runs are not counted twice.
    for trace in latest_attempts(traces):
        # A missing task means the wrong tasks file, so stop instead of skipping the trial.
        if trace.task_id not in by_id:
            raise LookupError(f"{trace.trial_id}: no task {trace.task_id!r}")
        scores.append(score_trial(trace, by_id[trace.task_id]))
    return scores


def write_scores(scores: Iterable[ScoreRecord], run_dir: Path) -> Path:
    """Write scores.jsonl in `run_dir`, replacing any earlier one. Returns its path.

    The file is rewritten whole, not appended to, so re-scoring after a grader fix leaves no
    stale lines behind.
    """
    path = run_dir / SCORES_FILENAME
    path.write_text("".join(score.to_json_line() + "\n" for score in scores))
    return path


def read_scores(run_dir: Path) -> list[ScoreRecord]:
    """The scores of a run, as write_scores() saved them."""
    lines = (run_dir / SCORES_FILENAME).read_text().splitlines()
    return [ScoreRecord.from_json_line(line) for line in lines if line.strip()]


def summarize(scores: Iterable[ScoreRecord]) -> Counter[str]:
    """How many trials got each outcome: "success" or a failure label.

    An INFRA trial has success None and the label INFRA, so it is counted under INFRA.
    """
    return Counter("success" if s.success else str(s.failure_label) for s in scores)
