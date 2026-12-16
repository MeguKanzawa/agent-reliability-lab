"""What a trial looks like on disk: one JSON line per trial, and one score line per trial.

Shared contract between the agent side and the scoring side. Change it only in a pull request
both authors approve.

The controller appends one TraceRecord per trial to results/<run>/<model>.jsonl. It never
grades anything. scripts/score_run.py reads the traces and writes one
ScoreRecord per trial to results/<run>/scores.jsonl. Raw traces stay untouched, so a grader
bug can be fixed and the run re-scored without calling any model again.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from arl.evaluation.labels import FailureLabel

SCHEMA_VERSION = 1
SCORES_FILENAME = "scores.jsonl"


class Condition(StrEnum):
    """The three experimental conditions. See arl.experiments.perturb for what each one sets."""

    BASELINE = "baseline"  # v1 shown and enforced, no retry
    STRESS = "stress"  # v2 shown and enforced, stale v1 docs, no retry
    RECOVERY = "recovery"  # as STRESS, plus a structured error and exactly one retry


class StopReason(StrEnum):
    """Why the agent loop stopped. This is not a grade: an answered trial can still be wrong."""

    ANSWERED = "answered"  # the model replied without calling a tool
    INVALID_CALL = "invalid_call"  # a call failed validation and no retry was left
    MAX_STEPS = "max_steps"  # the step limit was reached without a final answer
    INFRA_ERROR = "infra_error"  # the model server failed (timeout, 5xx, ...)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolCallRecord(_Record):
    """One tool call the model made, and whether the enforced schema accepted it."""

    step: int = Field(ge=0)  # the model turn that asked for it, counting from 0
    id: str
    name: str
    arguments: dict[str, Any]
    valid: bool
    error: str | None = None  # why the call was rejected; None when valid
    error_kind: Literal["unknown_tool", "invalid_arguments"] | None = None


class TraceRecord(_Record):
    """Everything about one trial, saved as one JSON line. Contains no score."""

    schema_version: int = SCHEMA_VERSION
    trial_id: str  # "<run>:<model>:<task_id>:<condition>:r<repeat>", stable across resumes
    run_name: str
    model: str  # config name, e.g. "qwen3.5-4b"
    condition: Condition
    task_id: str
    # The task's template, so results can be grouped without the tasks file. The controller
    # always sets it; it is optional so traces built to the Day-1 contract stay valid.
    template: str | None = None
    repeat: int = Field(ge=0)
    interface_version: str  # the tool version enforced: "v1" or "v2"
    shown_version: str  # the tool version shown to the model
    messages: list[dict[str, Any]]  # the full conversation, as sent to the model
    tool_calls: list[ToolCallRecord]
    retries_used: int = Field(ge=0)
    final_answer: str | None  # the model's last text; None if it never answered
    stop_reason: StopReason
    infra_error: str | None  # set when the trial ended on an InfraError
    model_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_s: float = Field(ge=0)  # wall-clock time of the whole trial
    cost_usd: float | None  # None for a self-hosted model (Qwen), which has no token price
    attempt: int = Field(ge=1)  # 1, or more when earlier attempts hit infra errors
    seed: int
    started_at: str  # UTC, ISO 8601
    code_version: str  # git commit, with "-dirty" if there were uncommitted changes

    def to_json_line(self) -> str:
        """This record as one line of JSON."""
        return self.model_dump_json()

    @classmethod
    def from_json_line(cls, line: str) -> TraceRecord:
        """Read one line of JSON into a record; a bad or unknown field raises ValidationError."""
        return cls.model_validate_json(line)


class ScoreRecord(_Record):
    """The score of one trial, written by scripts/score_run.py."""

    trial_id: str
    success: bool | None  # None for INFRA trials, which are excluded from success rates
    failure_label: FailureLabel | None  # None when success is True

    def to_json_line(self) -> str:
        """This record as one line of JSON."""
        return self.model_dump_json()

    @classmethod
    def from_json_line(cls, line: str) -> ScoreRecord:
        """Read one line of JSON into a record; a bad or unknown field raises ValidationError."""
        return cls.model_validate_json(line)
