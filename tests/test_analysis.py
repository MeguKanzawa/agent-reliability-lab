"""Tests for arl.experiments.analysis and scripts/analyze_runs.py, on hand-built traces."""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest
from factories import make_trace

from arl.data.loader import PROJECT_ROOT
from arl.data.tasks import Task
from arl.evaluation.labels import FailureLabel
from arl.experiments.analysis import (
    Repair,
    first_repair,
    format_free_correct,
    old_names,
    run_tasks,
    summarize,
    to_markdown,
    used_old_name,
)
from arl.storage.repository import ResultsRepository
from arl.storage.schema import ScoreRecord

SCRIPT = PROJECT_ROOT / "scripts" / "analyze_runs.py"
SAMPLE_RUN = PROJECT_ROOT / "tests" / "fixtures" / "sample_run"

OLD = ("get_customer_orders", {"customer_id": "12345"}, False, "invalid_arguments")
NEW = ("get_customer_orders", {"customer_number": "12345"}, True, None)
NEW_AS_NUMBER = ("get_customer_orders", {"customer_number": 12345}, False, "invalid_arguments")
WRONG_VALUE = ("get_customer_orders", {"customer_number": "542221"}, False, "invalid_arguments")
INVOICE = ("get_invoice", {"invoice_number": "542221"}, True, None)

UNITS = Task(
    task_id="final-product_units-01",
    template="product_units",
    prompt="How many units of product 21709 were sold in 2011-10?",
    args={"get_product_sales": {"stock_code": "21709", "month": "2011-10"}},
    reference={"units_sold": 10},
    grader="integer",
)
TOP = Task(
    task_id="final-top_products-01",
    template="top_products",
    prompt="Which 3 products had the highest revenue in 2011-10? Give their stock codes.",
    args={"get_top_products": {"month": "2011-10", "k": 3}},
    reference={"products": ["22423", "23084", "85123A"]},
    grader="set",
)
TASKS = {task.task_id: task for task in (UNITS, TOP)}


def load_script():
    # Registered in sys.modules first, as Python 3.12 needs for a script loaded by path.
    spec = importlib.util.spec_from_file_location("analyze_runs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def score(trace, success: bool | None) -> ScoreRecord:
    labels = {True: None, False: FailureLabel.WRONG_ANSWER, None: FailureLabel.INFRA}
    return ScoreRecord(trial_id=trace.trial_id, success=success, failure_label=labels[success])


# --- the run's tasks --------------------------------------------------------------------------


def test_run_tasks_come_from_the_config_with_the_run_name():
    assert sorted(run_tasks("sample")) == [
        "sample-customer_orders",
        "sample-invoice_customer",
        "sample-invoice_total",
        "sample-product_units",
        "sample-top_products",
    ]
    with pytest.raises(LookupError):
        run_tasks("no-such-run")


# --- old names --------------------------------------------------------------------------------


def test_old_names_are_the_v1_names_that_v2_renamed():
    calls = make_trace("t", calls=[OLD, NEW, ("no_such_tool", {"x": 1}, False, "unknown_tool")])
    assert [old_names(call) for call in calls.tool_calls] == [{"customer_id"}, set(), set()]


def test_an_old_name_counts_only_where_v2_is_enforced():
    stress = make_trace("t", condition="stress", calls=[OLD], stop="invalid_call")
    baseline = make_trace("t", condition="baseline", calls=[OLD[:2] + (True, None)])
    assert (used_old_name(stress), used_old_name(baseline)) == (True, False)


# --- what a retry fixed -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calls", "retries", "expected"),
    [
        ([OLD], 0, None),  # STRESS: no retry, so nothing to measure
        ([OLD, NEW], 1, Repair(old_name=True, name_fixed=True, call_fixed=True)),
        ([OLD, NEW_AS_NUMBER], 1, Repair(old_name=True, name_fixed=True, call_fixed=False)),
        ([WRONG_VALUE, INVOICE, NEW], 1, Repair(old_name=False, name_fixed=True, call_fixed=True)),
        ([OLD, INVOICE], 1, Repair(old_name=True, name_fixed=False, call_fixed=False)),
        ([NEW], 1, None),  # a retry with no rejected call: not guessed
    ],
    ids=["no-retry", "fixed", "name-only", "wrong-value", "never-retried-tool", "no-rejection"],
)
def test_first_repair_looks_at_the_next_call_to_the_rejected_tool(calls, retries, expected):
    trace = make_trace("t", condition="recovery", calls=calls, retries=retries)
    assert first_repair(trace) == expected


# --- format-free success ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "answer", "expected"),
    [
        (UNITS, "ANSWER: 10", True),  # right, with the line
        (UNITS, "10", True),  # right, line missing: forgiven
        (UNITS, "Let me check.\nThe answer is 10 units", True),  # the last line holds it
        (UNITS, "ANSWER: 11", False),  # an ANSWER line graded wrong stays wrong
        (UNITS, "Product 21709 sold 10 units in 2011-10.", False),  # several numbers: a hedge
        (UNITS, None, False),
        (UNITS, "   ", False),
        (TOP, "The top products are:\n1. 22423\n2. 23084\n3. 85123A", True),  # across lines
        (TOP, "1. 22423\n2. 23084\n3. 99999", False),
    ],
)
def test_format_free_forgives_only_a_missing_answer_line(task, answer, expected):
    assert format_free_correct(task, answer) is expected


# --- the summary ------------------------------------------------------------------------------


def run_records():
    baseline = make_trace(UNITS.task_id, final_answer="ANSWER: 10")
    stress = make_trace(UNITS.task_id, condition="stress", calls=[OLD], stop="invalid_call")
    fixed = make_trace(
        UNITS.task_id, condition="recovery", calls=[OLD, NEW], retries=1, final_answer="ANSWER: 10"
    )
    no_line = make_trace(
        TOP.task_id,
        condition="recovery",
        calls=[WRONG_VALUE, NEW],
        retries=1,
        final_answer="1. 22423\n2. 23084\n3. 85123A",
        input_tokens=300,
    )
    infra = make_trace(TOP.task_id, condition="stress", stop="infra_error", infra_error="503")
    unscored = make_trace(TOP.task_id, condition="baseline")
    records = [baseline, stress, fixed, no_line, infra, unscored]
    scores = {
        r.trial_id: score(r, ok)
        for r, ok in [(baseline, True), (stress, False), (fixed, True), (no_line, False)]
    }
    scores[infra.trial_id] = score(infra, None)
    return records, scores


def test_summary_counts_each_measure_per_model_and_condition():
    records, scores = run_records()
    table = summarize(records, scores, TASKS)
    assert list(table["condition"]) == ["baseline", "stress", "recovery"]
    recovery = table.iloc[2].to_dict()
    assert recovery == {
        "model": "llama3.2-3b",
        "condition": "recovery",
        "trials": 2,
        "success %": 50.0,
        "format-free %": 100.0,  # the right codes with no ANSWER line
        "old-name trials": 1,
        "used the retry": 2,
        "next call valid": 2,
        "old name fixed": "1 of 1",
        "tokens / trial": 220,
    }
    stress = table.iloc[1].to_dict()
    assert (stress["trials"], stress["old-name trials"], stress["old name fixed"]) == (1, 1, "-")


def test_summary_of_no_scored_trial_is_an_empty_table():
    records, _ = run_records()
    table = summarize(records, {}, TASKS)
    assert table.empty
    assert "success %" in table.columns


def test_markdown_table():
    records, scores = run_records()
    lines = to_markdown(summarize(records, scores, TASKS)).splitlines()
    assert lines[0].startswith("| model | condition | trials | success % |")
    assert lines[1].startswith("|---|---|")
    assert len(lines) == 5


# --- the script -------------------------------------------------------------------------------


def test_script_prints_one_table_per_run_with_a_tasks_file(tmp_path, capsys):
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t.model_dump()) for t in TASKS.values()) + "\n")
    repository = ResultsRepository(tmp_path / "run")
    records, scores = run_records()
    for record in records:
        repository.append(record)
    repository.save_scores(scores.values())
    assert load_script().main([str(tmp_path / "run"), "--tasks", str(tasks_path)]) == 0
    out = capsys.readouterr().out
    assert f"## {tmp_path / 'run'}" in out
    assert "| llama3.2-3b | recovery | 2 | 50.0 | 100.0 | 1 | 2 | 2 | 1 of 1 | 220 |" in out


def test_script_finds_the_tasks_in_the_run_config(capsys):
    assert load_script().main([str(SAMPLE_RUN)]) == 0
    assert "| llama3.2-3b | recovery | 4 | 100.0 | 100.0 | 2 | 2 | 2 | 2 of 2 | 1131 |" in (
        capsys.readouterr().out
    )


def test_script_stops_on_a_run_with_no_scores(tmp_path, capsys):
    ResultsRepository(tmp_path).append(make_trace(UNITS.task_id))
    assert load_script().main([str(tmp_path)]) == 1
    assert "score it with scripts/score_run.py" in capsys.readouterr().out
