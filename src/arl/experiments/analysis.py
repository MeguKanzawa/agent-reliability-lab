"""Measures that answer the research question directly, read from saved traces and scores.

The success rate (scored by arl.evaluation) says whether a task was solved. These say why, per
model and condition:

- old name: the trial made at least one call with a v1 parameter name while v2 was enforced;
- after the first rejected call, in a trial that used its retry: did the next call to that tool
  pass the check (call fixed), and did it drop the v1 names (name fixed, counted only when the
  rejected call used one);
- format-free success: the answer is right when a missing ANSWER line is forgiven. The same
  graders read the last line, then the whole text, of an answer that has no ANSWER line, so a
  format slip can be told apart from a wrong answer.

INFRA trials are left out, as in every success rate.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from arl.agents.prompts import ANSWER_PREFIX
from arl.agents.tools import RENAMES
from arl.data.loader import PROJECT_ROOT
from arl.data.tasks import Task
from arl.evaluation.graders import extract_answer, grade
from arl.evaluation.scoring import tasks_for_run
from arl.storage.schema import Condition, ScoreRecord, StopReason, ToolCallRecord, TraceRecord

CONDITION_ORDER = [condition.value for condition in Condition]
COLUMNS = {  # the summary's columns, as the table prints them
    "trials": "trials",
    "success": "success %",
    "format_free": "format-free %",
    "old_name": "old-name trials",
    "retried": "used the retry",
    "call_fixed": "next call valid",
    "name_fixed": "old name fixed",
    "tokens": "tokens / trial",
}


def run_tasks(run_name: str, configs_dir: Path = PROJECT_ROOT / "configs") -> dict[str, Task]:
    """A run's tasks by task_id, found as scripts/score_run.py finds them: from the config
    whose `name` is the run's name. Raises LookupError if no config has that name."""
    return {task.task_id: task for task in tasks_for_run(run_name, configs_dir)}


def old_names(call: ToolCallRecord) -> set[str]:
    """The v1 parameter names in `call` that v2 renamed."""
    return set(RENAMES.get(call.name, {})) & set(call.arguments)


def used_old_name(record: TraceRecord) -> bool:
    """True if a call in `record` used a v1 parameter name while v2 was enforced."""
    return record.interface_version == "v2" and any(map(old_names, record.tool_calls))


@dataclass(frozen=True)
class Repair:
    """What a model did after its first rejected call, in a trial that used its retry."""

    old_name: bool  # the rejected call used a v1 name
    name_fixed: bool  # the next call to that tool used no v1 name
    call_fixed: bool  # the next call to that tool passed the check


def first_repair(record: TraceRecord) -> Repair | None:
    """The Repair after the first rejected call, or None if the trial used no retry."""
    if not record.retries_used:
        return None
    calls = record.tool_calls
    first = next((i for i, call in enumerate(calls) if not call.valid), None)
    if first is None:  # a retry with no rejected call cannot happen; don't guess
        return None
    rejected = calls[first]
    after = next((call for call in calls[first + 1 :] if call.name == rejected.name), None)
    return Repair(
        old_name=bool(old_names(rejected)),
        name_fixed=after is not None and not old_names(after),
        call_fixed=after is not None and after.valid,
    )


def format_free_correct(task: Task, final_answer: str | None) -> bool:
    """True if the answer is right, forgiving a missing ANSWER line (see the module docstring).

    An answer with an ANSWER line is graded as it is: only a missing line is forgiven.
    """
    if grade(task, final_answer).correct:
        return True
    if not final_answer or not final_answer.strip() or extract_answer(final_answer) is not None:
        return False
    text = final_answer.strip()
    last_line = [line for line in text.splitlines() if line.strip()][-1]
    whole = " ".join(text.split())
    return any(grade(task, f"{ANSWER_PREFIX} {part}").correct for part in (last_line, whole))


def trial_rows(
    records: Iterable[TraceRecord], scores: Mapping[str, ScoreRecord], tasks: Mapping[str, Task]
) -> pd.DataFrame:
    """One row per trial with an outcome: the measures above, before any averaging."""
    rows = []
    for record in records:
        score = scores.get(record.trial_id)
        if record.stop_reason is StopReason.INFRA_ERROR or score is None or score.success is None:
            continue
        repair = first_repair(record)
        rows.append(
            {
                "model": record.model,
                "condition": record.condition.value,
                "success": bool(score.success),
                "format_free": format_free_correct(tasks[record.task_id], record.final_answer),
                "old_name": used_old_name(record),
                "retried": repair is not None,
                "call_fixed": repair is not None and repair.call_fixed,
                "old_name_retry": repair is not None and repair.old_name,
                "name_fixed": repair is not None and repair.old_name and repair.name_fixed,
                "tokens": record.input_tokens + record.output_tokens,
            }
        )
    return pd.DataFrame(rows)


def summarize(
    records: Iterable[TraceRecord], scores: Mapping[str, ScoreRecord], tasks: Mapping[str, Task]
) -> pd.DataFrame:
    """Per model and condition: trials, success and format-free success in percent, trials
    with an old name, retries, how many retries fixed the call (and the old name, out of the
    retries after an old name), and the mean tokens per trial."""
    rows = trial_rows(records, scores, tasks)
    if rows.empty:
        return pd.DataFrame(columns=["model", "condition", *COLUMNS.values()])
    groups = rows.groupby(["model", "condition"], sort=False)
    fixed, tried = groups["name_fixed"].sum(), groups["old_name_retry"].sum()
    table = pd.DataFrame(
        {
            "trials": groups.size(),
            "success": (groups["success"].mean() * 100).round(1),
            "format_free": (groups["format_free"].mean() * 100).round(1),
            "old_name": groups["old_name"].sum(),
            "retried": groups["retried"].sum(),
            "call_fixed": groups["call_fixed"].sum(),
            "name_fixed": pd.Series(
                [f"{f} of {t}" if t else "-" for f, t in zip(fixed, tried, strict=True)],
                index=fixed.index,
            ),
            "tokens": groups["tokens"].mean().round().astype(int),
        }
    ).reset_index()
    table["order"] = table["condition"].map(CONDITION_ORDER.index)
    table = table.sort_values(["model", "order"]).drop(columns="order")
    return table.rename(columns=COLUMNS).reset_index(drop=True)


def to_markdown(table: pd.DataFrame) -> str:
    """The table as a Markdown table, for the README, the report or a slide."""
    header = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    lines = ["| " + " | ".join(str(value) for value in row) + " |" for row in table.values]
    return "\n".join([header, rule, *lines])
