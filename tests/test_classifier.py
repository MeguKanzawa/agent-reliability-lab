"""Tests for arl.evaluation.classifier and arl.evaluation.scoring.

Uses two sample tasks: invoice_total (invoice 559790, total 326.4) and invoice_customer
(invoice 567855 -> customer 13220 -> United Kingdom, 92.8).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from factories import make_trace

from arl.data.tasks import load_tasks
from arl.evaluation import scoring
from arl.evaluation.classifier import classify, fetched_needed_data, score_trial
from arl.evaluation.graders import grade
from arl.evaluation.labels import FailureLabel
from arl.storage.schema import ScoreRecord

FIXTURES = Path(__file__).parent / "fixtures"
TASKS = {t.template: t for t in load_tasks(FIXTURES / "tasks_sample.jsonl")}
TOTAL = TASKS["invoice_total"]
CHAIN = TASKS["invoice_customer"]

V1_INVOICE = ("get_invoice", {"invoice_no": "559790"}, True, None)
V2_INVOICE = ("get_invoice", {"invoice_number": "559790"}, True, None)
STALE_INVOICE = ("get_invoice", {"invoice_no": "559790"}, False, "invalid_arguments")


def label(trace, task=TOTAL):
    return classify(trace, task, grade(task, trace.final_answer))


# --- one label per rule -------------------------------------------------------------------


def test_infra_error_is_infra_and_unscored():
    trace = make_trace(TOTAL.task_id, stop="infra_error", infra_error="timeout")
    score = score_trial(trace, TOTAL)
    assert score.failure_label is FailureLabel.INFRA
    assert score.success is None


def test_correct_answer_after_valid_call_succeeds():
    trace = make_trace(TOTAL.task_id, calls=[V1_INVOICE], final_answer="ANSWER: 326.40")
    assert score_trial(trace, TOTAL) == ScoreRecord(
        trial_id=trace.trial_id, success=True, failure_label=None
    )


def test_recovery_after_a_rejected_call_succeeds():
    trace = make_trace(
        TOTAL.task_id,
        condition="recovery",
        calls=[STALE_INVOICE, V2_INVOICE],
        retries=1,
        final_answer="ANSWER: 326.40",
    )
    assert score_trial(trace, TOTAL).success is True


def test_stress_trial_ending_on_a_stale_name_is_invalid_args():
    trace = make_trace(
        TOTAL.task_id, condition="stress", calls=[STALE_INVOICE], stop="invalid_call"
    )
    assert label(trace) is FailureLabel.INVALID_ARGS


def test_ending_on_a_tool_that_does_not_exist_is_wrong_tool():
    call = ("lookup_invoice", {"invoice_no": "559790"}, False, "unknown_tool")
    trace = make_trace(TOTAL.task_id, calls=[call], stop="invalid_call")
    assert label(trace) is FailureLabel.WRONG_TOOL


def test_calling_only_another_tool_is_wrong_tool():
    call = ("get_customer_orders", {"customer_id": "14548"}, True, None)
    trace = make_trace(TOTAL.task_id, calls=[call], final_answer="ANSWER: 100.00")
    assert label(trace) is FailureLabel.WRONG_TOOL


def test_answering_without_any_call_is_wrong_answer():
    trace = make_trace(TOTAL.task_id, final_answer="ANSWER: 100.00")
    assert label(trace) is FailureLabel.WRONG_ANSWER


def test_right_tool_with_the_doc_example_value_is_wrong_answer():
    call = ("get_invoice", {"invoice_no": "536365"}, True, None)  # copied from the stale docs
    trace = make_trace(TOTAL.task_id, calls=[call], final_answer="ANSWER: 139.12")
    assert not fetched_needed_data(trace, TOTAL)
    assert label(trace) is FailureLabel.WRONG_ANSWER


def test_right_data_wrong_answer_is_misread():
    trace = make_trace(
        TOTAL.task_id, condition="stress", calls=[V2_INVOICE], final_answer="ANSWER: 244.80"
    )
    assert fetched_needed_data(trace, TOTAL)  # v2 name mapped back to v1
    assert label(trace) is FailureLabel.MISREAD


def test_right_data_but_no_answer_line_is_wrong_answer():
    trace = make_trace(TOTAL.task_id, calls=[V1_INVOICE], final_answer="It is 326.40.")
    assert label(trace) is FailureLabel.WRONG_ANSWER


def test_step_limit_is_never_a_success():
    trace = make_trace(
        TOTAL.task_id, calls=[V1_INVOICE], stop="max_steps", final_answer="ANSWER: 326.40"
    )
    assert label(trace) is FailureLabel.WRONG_ANSWER


def test_step_limit_without_data_is_wrong_answer():
    trace = make_trace(TOTAL.task_id, stop="max_steps")
    assert label(trace) is FailureLabel.WRONG_ANSWER


def test_a_lucky_guess_without_calls_still_counts_as_success():
    trace = make_trace(TOTAL.task_id, final_answer="ANSWER: 326.40")
    assert score_trial(trace, TOTAL).success is True


# --- two-step tasks -----------------------------------------------------------------------


CHAIN_CALLS = [
    ("get_invoice", {"invoice_no": "567855"}, True, None),
    ("get_customer_orders", {"customer_id": "13220"}, True, None),
]


def test_two_step_task_needs_both_calls():
    trace = make_trace(CHAIN.task_id, calls=CHAIN_CALLS[:1], final_answer="ANSWER: UK | 92.80")
    assert not fetched_needed_data(trace, CHAIN)
    assert label(trace, CHAIN) is FailureLabel.WRONG_ANSWER


def test_two_step_task_with_both_calls_and_wrong_spend_is_misread():
    # 92.80 is right here too, so use the invoice total the model could confuse it with.
    trace = make_trace(
        CHAIN.task_id, calls=CHAIN_CALLS, final_answer="ANSWER: United Kingdom | 50.00"
    )
    assert label(trace, CHAIN) is FailureLabel.MISREAD


def test_two_step_task_succeeds():
    trace = make_trace(
        CHAIN.task_id, calls=CHAIN_CALLS, final_answer="ANSWER: United Kingdom | 92.80"
    )
    assert score_trial(trace, CHAIN).success is True


# --- guards -------------------------------------------------------------------------------


def test_score_trial_rejects_a_trace_for_another_task():
    trace = make_trace(CHAIN.task_id)
    with pytest.raises(ValueError, match="not sample-invoice_total"):
        score_trial(trace, TOTAL)


def test_unknown_interface_version_raises():
    trace = make_trace(TOTAL.task_id, calls=[V1_INVOICE], interface_version="v3")
    with pytest.raises(ValueError, match="interface version"):
        fetched_needed_data(trace, TOTAL)


# --- scoring a run folder -----------------------------------------------------------------


def write_run(run_dir: Path, name: str, traces) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / name
    path.write_text("".join(t.to_json_line() + "\n" for t in traces))
    return path


def test_score_a_run_folder_end_to_end(tmp_path):
    run_dir = tmp_path / "pilot"
    ok = make_trace(TOTAL.task_id, calls=[V1_INVOICE], final_answer="ANSWER: 326.40")
    failed = make_trace(
        TOTAL.task_id,
        model="qwen3.5-4b",
        condition="stress",
        calls=[STALE_INVOICE],
        stop="invalid_call",
    )
    write_run(run_dir, "llama3.2-3b.jsonl", [ok])
    write_run(run_dir, "qwen3.5-4b.jsonl", [failed])

    traces = scoring.read_traces(scoring.trace_files(run_dir))
    scores = scoring.score_traces(traces, TASKS.values())
    path = scoring.write_scores(scores, run_dir)

    assert path.name == "scores.jsonl"
    assert scoring.read_scores(run_dir) == scores
    assert scoring.trace_files(run_dir) == [
        run_dir / "llama3.2-3b.jsonl",
        run_dir / "qwen3.5-4b.jsonl",
    ]
    assert scoring.summarize(scores) == {"success": 1, "INVALID_ARGS": 1}


def test_only_the_latest_attempt_counts():
    first = make_trace(TOTAL.task_id, stop="infra_error", infra_error="timeout", attempt=1)
    second = make_trace(TOTAL.task_id, final_answer="ANSWER: 326.40", attempt=2)
    kept = scoring.latest_attempts([second, first])
    assert kept == [second]


def test_a_resumed_run_beats_an_earlier_infra_trace_with_more_attempts():
    # Session 1: three infra errors, saved as attempt 3. Session 2 runs it again from attempt 1.
    stale = make_trace(
        TOTAL.task_id,
        stop="infra_error",
        infra_error="APIConnectionError",
        attempt=3,
        started_at="2026-12-15T01:32:27+00:00",
    )
    rerun = make_trace(
        TOTAL.task_id,
        final_answer="ANSWER: 326.40",
        attempt=1,
        started_at="2026-12-15T01:37:28+00:00",
    )
    assert scoring.latest_attempts([stale, rerun]) == [rerun]
    assert scoring.latest_attempts([rerun, stale]) == [rerun]


def test_the_same_attempt_twice_is_an_error():
    trace = make_trace(TOTAL.task_id)
    with pytest.raises(ValueError, match="appears twice"):
        scoring.latest_attempts([trace, trace])


def test_empty_run_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        scoring.trace_files(tmp_path)


def test_bad_trace_line_names_file_and_line(tmp_path):
    path = write_run(tmp_path, "m.jsonl", [make_trace(TOTAL.task_id)])
    path.write_text(path.read_text() + "\n{broken\n")
    with pytest.raises(ValueError, match="m.jsonl, line 3"):
        scoring.read_traces([path])


def test_unknown_task_id_raises():
    with pytest.raises(LookupError, match="no task 'nope'"):
        scoring.score_traces([make_trace("nope")], TASKS.values())


def test_tasks_for_run_reads_the_matching_config(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "t.jsonl").write_text((FIXTURES / "tasks_sample.jsonl").read_text())
    (tmp_path / "configs" / "a.toml").write_text('name = "other"\ntasks_file = "x.jsonl"\n')
    (tmp_path / "configs" / "b.toml").write_text('name = "pilot"\ntasks_file = "data/t.jsonl"\n')
    assert len(scoring.tasks_for_run("pilot", tmp_path / "configs")) == 5
    with pytest.raises(LookupError, match="'final'"):
        scoring.tasks_for_run("final", tmp_path / "configs")


def test_real_configs_point_at_the_committed_task_files():
    configs = Path(__file__).parents[1] / "configs"
    assert len(scoring.tasks_for_run("pilot", configs)) == 20
    assert len(scoring.tasks_for_run("full", configs)) == 100
