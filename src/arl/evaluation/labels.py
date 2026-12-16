"""Failure labels: the score fields scripts/score_run.py adds to each trial.

Shared contract between the agent side and the scoring side. Change it only in a pull request
both authors approve.

Each trial gets `success` (True, False, or None for INFRA) and `failure_label` (None when the
trial succeeded). Scores are written to results/<run>/scores.jsonl as ScoreRecords (see
arl.storage.schema), never into the raw traces.
"""

from __future__ import annotations

from enum import StrEnum


class FailureLabel(StrEnum):
    """Why a trial failed. The classifier labels the first failure in the trace."""

    WRONG_TOOL = "WRONG_TOOL"  # called a tool that cannot answer, or one that does not exist
    INVALID_ARGS = "INVALID_ARGS"  # the schema rejected a call and no retry was left
    MISREAD = "MISREAD"  # the right data came back, but the answer misread it
    WRONG_ANSWER = "WRONG_ANSWER"  # valid calls, wrong (or no) final answer
    INFRA = "INFRA"  # timeout or server error: excluded from scores and reported apart
