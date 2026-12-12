"""Score one trial: success or not, and if not, why (the first failure in the trace).

The classifier reads only the trace's structured fields (the tool calls with their `valid` and
`error_kind`, `stop_reason`, `final_answer`), never the message text, so it does not depend on
how the runner phrases errors. The rules, in order:

1. INFRA         the trial ended on a server error. success is None: left out of the scores.
2. success       the model answered and the grader accepts the answer. A RECOVERY trial that
                 fixed a rejected call on its retry is a success.
3. WRONG_TOOL    the trial ended on a call to a tool that does not exist;
   INVALID_ARGS  the trial ended on a call whose arguments the schema rejected.
4. The data the task needs never came back (no accepted call returned the task's lookup):
   WRONG_TOOL    it called some other tool instead;
   WRONG_ANSWER  otherwise: no calls at all, the right tool with other values (such as the
                 example values from the stale docs), or the step limit.
5. The data came back but the answer is wrong: MISREAD. No answer at all: WRONG_ANSWER.

"The data came back" means an accepted call to each tool the task names, with exactly the
task's arguments once renamed to v1. For a two-step task that is both calls.
"""

from __future__ import annotations

from arl.agents.tools import to_canonical
from arl.data.tasks import Task
from arl.evaluation.graders import Grade, grade
from arl.evaluation.labels import FailureLabel
from arl.storage.schema import ScoreRecord, StopReason, ToolCallRecord, TraceRecord


def fetched_needed_data(trace: TraceRecord, task: Task) -> bool:
    """True if an accepted call returned each lookup the task needs."""
    accepted = {(call.name, _canonical_key(trace, call)) for call in trace.tool_calls if call.valid}
    return all((tool, _key(args)) in accepted for tool, args in task.args.items())


def classify(trace: TraceRecord, task: Task, result: Grade) -> FailureLabel | None:
    """The failure label for a trial, or None if it succeeded. See the module docstring."""
    if trace.stop_reason is StopReason.INFRA_ERROR or trace.infra_error is not None:
        return FailureLabel.INFRA
    if trace.stop_reason is StopReason.ANSWERED and result.correct:
        return None

    if trace.stop_reason is StopReason.INVALID_CALL:
        rejected = [call for call in trace.tool_calls if not call.valid]
        if rejected and rejected[-1].error_kind == "unknown_tool":
            return FailureLabel.WRONG_TOOL
        return FailureLabel.INVALID_ARGS

    if not fetched_needed_data(trace, task):
        needed = set(task.args)
        if any(call.name not in needed for call in trace.tool_calls):
            return FailureLabel.WRONG_TOOL
        return FailureLabel.WRONG_ANSWER

    if trace.stop_reason is StopReason.ANSWERED and result.answer:
        return FailureLabel.MISREAD
    return FailureLabel.WRONG_ANSWER


def score_trial(trace: TraceRecord, task: Task) -> ScoreRecord:
    """Grade and classify one trial."""
    if trace.task_id != task.task_id:
        raise ValueError(f"{trace.trial_id}: trace is for {trace.task_id}, not {task.task_id}")
    label = classify(trace, task, grade(task, trace.final_answer))
    success = None if label is FailureLabel.INFRA else label is None
    return ScoreRecord(trial_id=trace.trial_id, success=success, failure_label=label)


def _canonical_key(trace: TraceRecord, call: ToolCallRecord) -> tuple:
    version = trace.interface_version
    if version not in ("v1", "v2"):
        raise ValueError(f"{trace.trial_id}: unknown interface version {version!r}")
    return _key(to_canonical(call.name, version, call.arguments))


def _key(arguments: dict) -> tuple:
    return tuple(sorted(arguments.items()))
