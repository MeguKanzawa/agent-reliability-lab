"""Tests for arl.storage: the trace and score record formats."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from arl.evaluation.labels import FailureLabel
from arl.storage.schema import (
    SCHEMA_VERSION,
    Condition,
    ScoreRecord,
    StopReason,
    ToolCallRecord,
    TraceRecord,
)


def make_record(**overrides) -> TraceRecord:
    fields = {
        "trial_id": "pilot:qwen3.5-4b:t1:stress:r0",
        "run_name": "pilot",
        "model": "qwen3.5-4b",
        "condition": "stress",
        "task_id": "t1",
        "repeat": 0,
        "interface_version": "v2",
        "shown_version": "v2",
        "messages": [{"role": "user", "content": "What was the total of invoice 559790?"}],
        "tool_calls": [
            {
                "step": 0,
                "id": "c1",
                "name": "get_invoice",
                "arguments": {"invoice_no": "559790"},
                "valid": False,
                "error": "unexpected argument 'invoice_no'",
                "error_kind": "invalid_arguments",
            }
        ],
        "retries_used": 0,
        "final_answer": None,
        "stop_reason": "invalid_call",
        "infra_error": None,
        "model_calls": 1,
        "input_tokens": 812,
        "output_tokens": 24,
        "latency_s": 0.84,
        "cost_usd": None,
        "attempt": 1,
        "seed": 7,
        "started_at": "2026-12-11T14:00:00+00:00",
        "code_version": "452b5e5",
    }
    return TraceRecord(**{**fields, **overrides})


def test_trace_record_round_trips_through_json():
    record = make_record()
    line = record.to_json_line()
    assert "\n" not in line
    assert TraceRecord.from_json_line(line) == record


def test_trace_record_parses_enums_and_nested_calls():
    record = make_record()
    assert record.condition is Condition.STRESS
    assert record.stop_reason is StopReason.INVALID_CALL
    assert isinstance(record.tool_calls[0], ToolCallRecord)
    assert record.schema_version == SCHEMA_VERSION


def test_trace_record_writes_enums_as_plain_strings():
    data = json.loads(make_record().to_json_line())
    assert data["condition"] == "stress"
    assert data["stop_reason"] == "invalid_call"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("condition", "chaos"),
        ("stop_reason", "gave_up"),
        ("retries_used", -1),
        ("attempt", 0),
        ("latency_s", -0.1),
    ],
)
def test_trace_record_rejects_bad_values(field, value):
    with pytest.raises(ValidationError):
        make_record(**{field: value})


def test_trace_record_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="Extra inputs"):
        make_record(success=True)  # scores live in scores.jsonl, not in traces


def test_trace_record_is_immutable():
    with pytest.raises(ValidationError):
        make_record().model = "other"


def test_tool_call_record_rejects_unknown_error_kind():
    with pytest.raises(ValidationError):
        ToolCallRecord(step=0, id="c", name="x", arguments={}, valid=False, error_kind="typo")


def test_score_record_round_trips():
    score = ScoreRecord(trial_id="t", success=False, failure_label="INVALID_ARGS")
    assert score.failure_label is FailureLabel.INVALID_ARGS
    assert ScoreRecord.from_json_line(score.to_json_line()) == score


def test_score_record_allows_infra_without_success():
    score = ScoreRecord(trial_id="t", success=None, failure_label=FailureLabel.INFRA)
    assert score.success is None
