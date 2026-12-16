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


CHAIN_CALLS = [
    ("get_invoice", {"invoice_no": "567855"}, True, None),
    ("get_customer_orders", {"customer_id": "13220"}, True, None),
]


def test_infra_error_is_infra_and_unscored():
    trace = make_trace(TOTAL.task_id, stop="infra_error", infra_error="timeout")
    score = score_trial(trace, TOTAL)
    assert score.failure_label is FailureLabel.INFRA
    assert score.success is None


def test_a_correct_answer_succeeds():
    trace = make_trace(TOTAL.task_id, calls=[V1_INVOICE], final_answer="ANSWER: 326.40")
    assert score_trial(trace, TOTAL) == ScoreRecord(
        trial_id=trace.trial_id, success=True, failure_label=None
    )
    # A rejected call that the model then fixes does not count against it.
    recovered = make_trace(
        TOTAL.task_id,
        condition="recovery",
        calls=[STALE_INVOICE, V2_INVOICE],
        retries=1,
        final_answer="ANSWER: 326.40",
    )
    assert score_trial(recovered, TOTAL).success is True
    # Neither does a lucky guess with no call: success is judged on the answer.
    guess = make_trace(TOTAL.task_id, final_answer="ANSWER: 326.40")
    assert score_trial(guess, TOTAL).success is True
    chain = make_trace(
        CHAIN.task_id, calls=CHAIN_CALLS, final_answer="ANSWER: United Kingdom | 92.80"
    )
    assert score_trial(chain, CHAIN).success is True


def test_a_trial_ending_on_a_stale_name_is_invalid_args():
    trace = make_trace(
        TOTAL.task_id, condition="stress", calls=[STALE_INVOICE], stop="invalid_call"
    )
    assert label(trace) is FailureLabel.INVALID_ARGS


def test_a_tool_that_does_not_exist_or_only_another_tool_is_wrong_tool():
    unknown = ("lookup_invoice", {"invoice_no": "559790"}, False, "unknown_tool")
    assert label(make_trace(TOTAL.task_id, calls=[unknown], stop="invalid_call")) is (
        FailureLabel.WRONG_TOOL
    )
    other = ("get_customer_orders", {"customer_id": "14548"}, True, None)
    trace = make_trace(TOTAL.task_id, calls=[other], final_answer="ANSWER: 100.00")
    assert label(trace) is FailureLabel.WRONG_TOOL


def test_no_data_or_no_usable_answer_is_wrong_answer():
    doc_example = ("get_invoice", {"invoice_no": "536365"}, True, None)  # from the stale docs
    cases = {
        "no call": make_trace(TOTAL.task_id, final_answer="ANSWER: 100.00"),
        "doc example value": make_trace(
            TOTAL.task_id, calls=[doc_example], final_answer="ANSWER: 139.12"
        ),
        "no ANSWER line": make_trace(
            TOTAL.task_id, calls=[V1_INVOICE], final_answer="It is 326.40."
        ),
        # The step limit is never a success, even with the right number in the last message.
        "step limit": make_trace(
            TOTAL.task_id, calls=[V1_INVOICE], stop="max_steps", final_answer="ANSWER: 326.40"
        ),
        "step limit, no data": make_trace(TOTAL.task_id, stop="max_steps"),
    }
    for name, trace in cases.items():
        assert label(trace) is FailureLabel.WRONG_ANSWER, name
    assert not fetched_needed_data(cases["doc example value"], TOTAL)
    # A two-step task needs both lookups.
    half = make_trace(CHAIN.task_id, calls=CHAIN_CALLS[:1], final_answer="ANSWER: UK | 92.80")
    assert not fetched_needed_data(half, CHAIN)
    assert label(half, CHAIN) is FailureLabel.WRONG_ANSWER


def test_right_data_wrong_answer_is_misread():
    trace = make_trace(
        TOTAL.task_id, condition="stress", calls=[V2_INVOICE], final_answer="ANSWER: 244.80"
    )
    assert fetched_needed_data(trace, TOTAL)  # v2 name mapped back to v1
    assert label(trace) is FailureLabel.MISREAD
    chain = make_trace(
        CHAIN.task_id, calls=CHAIN_CALLS, final_answer="ANSWER: United Kingdom | 50.00"
    )
    assert label(chain, CHAIN) is FailureLabel.MISREAD


# --- guards -------------------------------------------------------------------------------


def test_mismatched_task_or_unknown_interface_version_raises():
    with pytest.raises(ValueError, match="not sample-invoice_total"):
        score_trial(make_trace(CHAIN.task_id), TOTAL)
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


def test_the_newest_attempt_wins_and_a_duplicate_is_an_error():
    first = make_trace(TOTAL.task_id, stop="infra_error", infra_error="timeout", attempt=1)
    second = make_trace(TOTAL.task_id, final_answer="ANSWER: 326.40", attempt=2)
    assert scoring.latest_attempts([second, first]) == [second]
    with pytest.raises(ValueError, match="appears twice"):
        scoring.latest_attempts([first, first])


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


def test_scoring_errors_name_the_problem(tmp_path):
    with pytest.raises(FileNotFoundError):
        scoring.trace_files(tmp_path)  # no trace files
    path = write_run(tmp_path, "m.jsonl", [make_trace(TOTAL.task_id)])
    path.write_text(path.read_text() + "\n{broken\n")
    with pytest.raises(ValueError, match="m.jsonl, line 3"):
        scoring.read_traces([path])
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
    # The real configs point at the committed task files.
    configs = Path(__file__).parents[1] / "configs"
    assert len(scoring.tasks_for_run("pilot", configs)) == 20
    assert len(scoring.tasks_for_run("full", configs)) == 100
