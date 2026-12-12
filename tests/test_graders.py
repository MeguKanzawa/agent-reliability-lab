"""Tests for arl.evaluation.graders.

The last section is the check from the split guide: every grader accepts the answer a perfect
model would give, for the sample tasks, for tasks built on the fixture, and for every task in
the committed pilot and final files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arl.data import reference
from arl.data.loader import load_raw
from arl.data.processor import clean
from arl.data.task_builder import build_tasks, split_pools
from arl.data.tasks import Task, load_tasks
from arl.evaluation.graders import (
    STOCK_CODE,
    answer_line,
    extract_answer,
    grade,
    parse_codes,
    parse_number,
)

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = {t.template: t for t in load_tasks(FIXTURES / "tasks_sample.jsonl")}
COMMITTED = [
    task
    for name in ("pilot", "final")
    for task in load_tasks(ROOT / "data" / f"tasks_{name}.jsonl")
]


def task(template: str) -> Task:
    """The sample task for a template. References:
    invoice_total 326.4 · product_units 70 · top_products 47566, 47590B, 22776 ·
    customer_orders 1 invoice, 214.94 · invoice_customer United Kingdom, 92.8"""
    return SAMPLE[template]


# --- finding the answer -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ANSWER: 326.40", "326.40"),
        ("The invoice totals 326.40.\nANSWER: 326.40", "326.40"),
        ("**ANSWER:** 326.40", "326.40"),
        ("**ANSWER: 326.40**", "326.40"),
        ("`ANSWER:` 326.40", "326.40"),
        ("> ANSWER: 326.40", "326.40"),
        ("answer: 326.40", "326.40"),
        ("ANSWER: 1.00\nOn second thought:\nANSWER: 326.40", "326.40"),  # last line wins
        ("ANSWER:", ""),
    ],
)
def test_extract_answer_finds_the_last_answer_line(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("text", [None, "", "The total is 326.40.", "My final ANSWER: 326.40"])
def test_extract_answer_needs_a_line_starting_with_answer(text):
    assert extract_answer(text) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("326.40", 326.4),
        ("£1,921.37", 1921.37),
        ("1921.37 GBP", 1921.37),
        ("70 units", 70.0),
        (".5", 0.5),
        ("none", None),
        ("326.40 or 326.00", None),  # two numbers: ambiguous
    ],
)
def test_parse_number(value, expected):
    assert parse_number(value) == expected


def test_parse_codes_ignores_descriptions_and_case():
    text = "47566 (PARTY BUNTING), 47590b - pink happy birthday bunting and 22776"
    assert parse_codes(text) == {"47566", "47590B", "22776"}


def test_parse_codes_ignores_longer_numbers():
    assert parse_codes("invoice 5365651 in 2011") == set()


# --- each grader --------------------------------------------------------------------------


@pytest.mark.parametrize("answer", ["326.40", "326.4", "£326.40", "326.41", "326.39"])
def test_number_accepts_within_a_cent(answer):
    assert grade(task("invoice_total"), f"ANSWER: {answer}").correct


@pytest.mark.parametrize("answer", ["326.42", "92.80", "three hundred", "326.40 | 92.80"])
def test_number_rejects_others(answer):
    assert not grade(task("invoice_total"), f"ANSWER: {answer}").correct


@pytest.mark.parametrize("answer", ["70", "70 units", "70.0"])
def test_integer_accepts_exact(answer):
    assert grade(task("product_units"), f"ANSWER: {answer}").correct


@pytest.mark.parametrize("answer", ["71", "69.5", "70 units in 2011-05"])
def test_integer_rejects_others(answer):
    assert not grade(task("product_units"), f"ANSWER: {answer}").correct


@pytest.mark.parametrize(
    "answer",
    [
        "47566, 47590B, 22776",
        "22776 | 47566 | 47590B",
        "47566 (PARTY BUNTING), 47590B (PINK HAPPY BIRTHDAY BUNTING), 22776",
        "47566 47590b 22776",
    ],
)
def test_set_accepts_same_codes_in_any_order(answer):
    assert grade(task("top_products"), f"ANSWER: {answer}").correct


def test_set_rejects_a_missing_code():
    result = grade(task("top_products"), "ANSWER: 47566, 47590B")
    assert not result.correct
    assert result.reason == "codes differ: missing ['22776']"


def test_set_rejects_an_extra_code():
    result = grade(task("top_products"), "ANSWER: 47566, 47590B, 22776, 22086")
    assert not result.correct
    assert result.reason == "codes differ: extra ['22086']"


@pytest.mark.parametrize("answer", ["1 | 214.94", "1 invoice | £214.94", "1|214.94", "1 | 214.945"])
def test_fields_accepts_values_in_order(answer):
    assert grade(task("customer_orders"), f"ANSWER: {answer}").correct


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("214.94 | 1", "invoices: expected 1, got 214.94"),  # swapped
        ("1, 214.94", "expected 2 values separated by '|', got 1"),
        ("1 | 214.94 | UK", "expected 2 values separated by '|', got 3"),
        ("2 | 214.94", "invoices: expected 1, got 2"),
    ],
)
def test_fields_rejects_with_a_reason(answer, reason):
    result = grade(task("customer_orders"), f"ANSWER: {answer}")
    assert not result.correct
    assert result.reason == reason


@pytest.mark.parametrize(
    "answer", ["United Kingdom | 92.80", "united kingdom | 92.8", "The United Kingdom. | 92.80"]
)
def test_fields_compares_text_without_case_or_punctuation(answer):
    assert grade(task("invoice_customer"), f"ANSWER: {answer}").correct


@pytest.mark.parametrize("answer", ["UK | 92.80", "France | 92.80", "United Kingdom | 379.28"])
def test_fields_rejects_wrong_text_or_number(answer):
    assert not grade(task("invoice_customer"), f"ANSWER: {answer}").correct


# --- grade() as a whole -------------------------------------------------------------------


def test_grade_reports_why_there_is_no_answer():
    t = task("invoice_total")
    assert grade(t, None).reason == "no final answer"
    assert grade(t, "The total is 326.40.").reason == "no ANSWER: line"
    assert grade(t, "ANSWER:").reason == "empty ANSWER: line"


def test_grade_keeps_the_answer_text():
    result = grade(task("invoice_total"), "Looked it up.\nANSWER: 326.40")
    assert result.correct
    assert result.answer == "326.40"
    assert result.reason == "correct"


def test_grade_rejects_unknown_grader():
    bad = task("invoice_total").model_copy(update={"grader": "vibes"})
    with pytest.raises(ValueError, match="unknown grader"):
        grade(bad, "ANSWER: 1")


def test_single_value_graders_need_one_reference_field():
    bad = task("invoice_total").model_copy(update={"reference": {"a": 1.0, "b": 2.0}})
    with pytest.raises(ValueError, match="one field"):
        grade(bad, "ANSWER: 1")


@pytest.mark.parametrize("value", [True, None])
def test_unsupported_reference_values_raise(value):
    bad = task("customer_orders").model_copy(update={"reference": {"a": value, "b": 1.0}})
    with pytest.raises(TypeError):
        grade(bad, "ANSWER: 1 | 1")


def test_answer_line_formats_money_and_lists():
    assert answer_line({"country": "EIRE", "total_spend": 92.8}) == "ANSWER: EIRE | 92.80"
    assert answer_line({"products": ["47566", "22776"]}) == "ANSWER: 47566, 22776"
    assert answer_line({"units_sold": 70}) == "ANSWER: 70"


# --- a perfect model passes every task ----------------------------------------------------


@pytest.fixture(scope="module")
def df():
    return clean(load_raw(FIXTURES / "retail_sample.csv"))[0]


@pytest.mark.parametrize("t", list(SAMPLE.values()), ids=lambda t: t.task_id)
def test_graders_accept_the_solver_on_sample_tasks(df, t):
    result = grade(t, answer_line(reference.solve(t, df)))
    assert result.correct, result.reason


def test_graders_accept_the_solver_on_fixture_tasks(df):
    pools = split_pools(df, pilot_share=0, pilot_months=0)[1]
    for t in build_tasks(df, "fx", 5, seed=3, pools=pools):
        result = grade(t, answer_line(reference.solve(t, df)))
        assert result.correct, (t.task_id, result.reason)


@pytest.mark.parametrize("t", COMMITTED, ids=lambda t: t.task_id)
def test_graders_accept_the_reference_of_every_committed_task(t):
    result = grade(t, answer_line(t.reference))
    assert result.correct, result.reason


def test_every_committed_top_products_code_is_one_the_grader_can_read():
    codes = [c for t in COMMITTED if t.template == "top_products" for c in t.reference["products"]]
    assert codes
    assert all(STOCK_CODE.fullmatch(code) for code in codes)
