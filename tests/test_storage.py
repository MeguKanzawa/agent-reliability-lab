"""Tests for arl.storage: the trace and score record formats, and ResultsRepository."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from pydantic import ValidationError

from arl.evaluation.labels import FailureLabel
from arl.storage.repository import FRAME_COLUMNS, ResultsRepository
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
        "template": "invoice_total",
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


# --- ResultsRepository --------------------------------------------------------------------


def record_for(n: int, model: str = "qwen3.5-4b", **overrides) -> TraceRecord:
    return make_record(trial_id=f"pilot:{model}:t{n}:stress:r0", model=model, **overrides)


def test_append_then_load_round_trips(tmp_path):
    repo = ResultsRepository(tmp_path / "run")
    records = [record_for(1), record_for(2)]
    for record in records:
        repo.append(record)
    assert repo.load_traces("qwen3.5-4b") == records
    assert repo.completed_ids("qwen3.5-4b") == {r.trial_id for r in records}
    assert repo.traces_path("qwen3.5-4b").read_text().count("\n") == 2


def test_each_model_gets_its_own_file(tmp_path):
    repo = ResultsRepository(tmp_path)
    repo.append(record_for(1, model="qwen3.5-4b"))
    repo.append(record_for(1, model="llama3.2-3b"))
    assert [p.name for p in repo.trace_files()] == ["llama3.2-3b.jsonl", "qwen3.5-4b.jsonl"]
    assert len(repo.load_traces()) == 2
    assert len(repo.load_traces("llama3.2-3b")) == 1


def test_missing_folder_loads_as_empty(tmp_path):
    repo = ResultsRepository(tmp_path / "nothing")
    assert repo.trace_files() == []
    assert repo.load_traces() == []
    assert repo.load_scores() == {}
    assert repo.read_meta("qwen3.5-4b") == {}


def test_half_written_last_line_is_skipped_then_cut(tmp_path, caplog):
    repo = ResultsRepository(tmp_path)
    repo.append(record_for(1))
    path = repo.traces_path("qwen3.5-4b")
    with path.open("a") as f:
        f.write(record_for(2).to_json_line()[:50])  # the process died mid-write
    assert repo.completed_ids("qwen3.5-4b") == {record_for(1).trial_id}
    assert "half-written" in caplog.text
    repo.append(record_for(2))
    assert [r.trial_id for r in repo.load_traces("qwen3.5-4b")] == [
        record_for(1).trial_id,
        record_for(2).trial_id,
    ]


def test_cut_handles_a_file_with_only_a_partial_line(tmp_path):
    repo = ResultsRepository(tmp_path)
    repo.traces_path("qwen3.5-4b").write_text('{"trial_id": "x"')
    repo.append(record_for(1))
    assert len(repo.load_traces("qwen3.5-4b")) == 1


def test_a_corrupt_line_in_the_middle_is_an_error(tmp_path):
    repo = ResultsRepository(tmp_path)
    repo.traces_path("qwen3.5-4b").write_text("{bad}\n" + record_for(1).to_json_line() + "\n")
    with pytest.raises(ValueError, match="line 1"):
        repo.load_traces()


def test_a_repeated_trial_keeps_the_later_line(tmp_path, caplog):
    repo = ResultsRepository(tmp_path)
    repo.append(record_for(1, attempt=1))
    repo.append(record_for(1, attempt=2))
    [record] = repo.load_traces()
    assert record.attempt == 2
    assert "appears twice" in caplog.text


def test_a_trial_saved_as_infra_is_not_completed(tmp_path, caplog):
    repo = ResultsRepository(tmp_path)
    repo.append(record_for(1, stop_reason="infra_error", infra_error="503", tool_calls=[]))
    assert repo.completed_ids("qwen3.5-4b") == set()
    repo.append(record_for(1))  # the resumed run's try replaces it, without a warning
    assert repo.completed_ids("qwen3.5-4b") == {record_for(1).trial_id}
    [record] = repo.load_traces()
    assert record.stop_reason is StopReason.INVALID_CALL
    assert "appears twice" not in caplog.text


def test_blank_lines_are_ignored(tmp_path):
    repo = ResultsRepository(tmp_path)
    repo.traces_path("qwen3.5-4b").write_text("\n" + record_for(1).to_json_line() + "\n\n")
    assert len(repo.load_traces()) == 1


def test_scores_round_trip_and_are_not_read_as_traces(tmp_path):
    repo = ResultsRepository(tmp_path)
    repo.append(record_for(1))
    scores = [ScoreRecord(trial_id=record_for(1).trial_id, success=True, failure_label=None)]
    repo.save_scores(scores)
    assert repo.load_scores() == {scores[0].trial_id: scores[0]}
    assert [p.name for p in repo.trace_files()] == ["qwen3.5-4b.jsonl"]


def test_meta_round_trips(tmp_path):
    repo = ResultsRepository(tmp_path / "run")
    repo.write_meta("qwen3.5-4b", {"sessions": [{"code_version": "abc"}]})
    assert repo.read_meta("qwen3.5-4b") == {"sessions": [{"code_version": "abc"}]}


def test_to_frame_flattens_traces_and_joins_scores(tmp_path):
    repo = ResultsRepository(tmp_path)
    repo.append(record_for(1))
    repo.append(record_for(2, cost_usd=0.002))
    repo.save_scores(
        [ScoreRecord(trial_id=record_for(1).trial_id, success=False, failure_label="INVALID_ARGS")]
    )
    frame = repo.to_frame().set_index("trial_id")
    assert list(frame.reset_index().columns) == FRAME_COLUMNS
    first, second = frame.loc[record_for(1).trial_id], frame.loc[record_for(2).trial_id]
    assert (first["success"], first["failure_label"]) == (False, "INVALID_ARGS")
    assert pd.isna(second["success"]) and pd.isna(second["failure_label"])
    assert (first["tool_call_count"], first["invalid_call_count"]) == (1, 1)
    assert first["condition"] == "stress"
    assert pd.isna(first["cost_usd"]) and second["cost_usd"] == pytest.approx(0.002)


def test_to_frame_of_an_empty_run_has_the_columns(tmp_path):
    frame = ResultsRepository(tmp_path).to_frame()
    assert frame.empty
    assert list(frame.columns) == FRAME_COLUMNS
