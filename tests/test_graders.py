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


def test_extract_answer_finds_the_last_answer_line():
    assert extract_answer("The invoice totals 326.40.\nANSWER: 326.40") == "326.40"
    assert extract_answer("**ANSWER:** 326.40") == "326.40"  # markdown around the prefix
    assert extract_answer("answer: 326.40") == "326.40"  # any case
    assert extract_answer("ANSWER: 1.00\nOn second thought:\nANSWER: 326.40") == "326.40"
    assert extract_answer("ANSWER:") == ""
    # No line that starts with ANSWER: means no answer at all.
    for text in (None, "The total is 326.40.", "My final ANSWER: 326.40"):
        assert extract_answer(text) is None


def test_parse_number_and_codes():
    assert parse_number("£1,921.37") == 1921.37  # currency sign and thousands separator
    assert parse_number("70 units") == 70.0
    assert parse_number(".5") == 0.5
    assert parse_number("none") is None
    assert parse_number("326.40 or 326.00") is None  # two numbers: ambiguous
    text = "47566 (PARTY BUNTING), 47590b - pink happy birthday bunting and 22776"
    assert parse_codes(text) == {"47566", "47590B", "22776"}  # descriptions and case ignored
    assert parse_codes("invoice 5365651 in 2011") == set()  # longer numbers are not codes


# --- each grader --------------------------------------------------------------------------


def correct(template: str, answer: str) -> bool:
    return grade(task(template), f"ANSWER: {answer}").correct


def test_number_grader_accepts_within_a_cent():
    for answer in ("326.40", "£326.40", "326.41", "326.39"):
        assert correct("invoice_total", answer), answer
    for answer in ("326.42", "three hundred", "326.40 | 92.80"):
        assert not correct("invoice_total", answer), answer


def test_integer_grader_needs_the_exact_count():
    for answer in ("70", "70 units", "70.0"):
        assert correct("product_units", answer), answer
    for answer in ("71", "69.5", "70 units in 2011-05"):
        assert not correct("product_units", answer), answer


def test_set_grader_ignores_order_and_names_missing_or_extra_codes():
    for answer in ("22776 | 47566 | 47590B", "47566 (PARTY BUNTING), 47590b, 22776"):
        assert correct("top_products", answer), answer
    missing = grade(task("top_products"), "ANSWER: 47566, 47590B")
    assert (missing.correct, missing.reason) == (False, "codes differ: missing ['22776']")
    extra = grade(task("top_products"), "ANSWER: 47566, 47590B, 22776, 22086")
    assert (extra.correct, extra.reason) == (False, "codes differ: extra ['22086']")


def test_fields_grader_checks_each_value_in_order():
    for answer in ("1 | 214.94", "1 invoice | £214.94", "1|214.94"):
        assert correct("customer_orders", answer), answer
    for answer, reason in [
        ("214.94 | 1", "invoices: expected 1, got 214.94"),  # swapped
        ("1, 214.94", "expected 2 values separated by '|', got 1"),
        ("1 | 214.94 | UK", "expected 2 values separated by '|', got 3"),
    ]:
        result = grade(task("customer_orders"), f"ANSWER: {answer}")
        assert (result.correct, result.reason) == (False, reason)


def test_fields_grader_compares_text_without_case_or_punctuation():
    for answer in ("united kingdom | 92.8", "The United Kingdom. | 92.80"):
        assert correct("invoice_customer", answer), answer
    for answer in ("UK | 92.80", "United Kingdom | 379.28"):
        assert not correct("invoice_customer", answer), answer


# --- grade() as a whole -------------------------------------------------------------------


def test_grade_reports_why_and_keeps_the_answer_text():
    t = task("invoice_total")
    assert grade(t, None).reason == "no final answer"
    assert grade(t, "The total is 326.40.").reason == "no ANSWER: line"
    assert grade(t, "ANSWER:").reason == "empty ANSWER: line"
    result = grade(t, "Looked it up.\nANSWER: 326.40")
    assert (result.correct, result.answer, result.reason) == (True, "326.40", "correct")


def test_grade_rejects_a_broken_task():
    t = task("invoice_total")
    with pytest.raises(ValueError, match="unknown grader"):
        grade(t.model_copy(update={"grader": "vibes"}), "ANSWER: 1")
    with pytest.raises(ValueError, match="one field"):
        grade(t.model_copy(update={"reference": {"a": 1.0, "b": 2.0}}), "ANSWER: 1")
    for value in (True, None):  # a bool is not a number, and None is no value
        bad = task("customer_orders").model_copy(update={"reference": {"a": value, "b": 1.0}})
        with pytest.raises(TypeError):
            grade(bad, "ANSWER: 1 | 1")


def test_answer_line_formats_money_and_lists():
    assert answer_line({"country": "EIRE", "total_spend": 92.8}) == "ANSWER: EIRE | 92.80"
    assert answer_line({"products": ["47566", "22776"]}) == "ANSWER: 47566, 22776"
    assert answer_line({"units_sold": 70}) == "ANSWER: 70"


# --- a perfect model passes every task ----------------------------------------------------


def test_a_perfect_model_passes_every_task():
    """The solver's answer passes on the sample and fixture tasks, and the stored reference
    passes on every committed pilot and final task. Failures list every task that failed."""
    df = clean(load_raw(FIXTURES / "retail_sample.csv"))[0]
    pools = split_pools(df, pilot_share=0, pilot_months=0)[1]
    solved = [*SAMPLE.values(), *build_tasks(df, "fx", 5, seed=3, pools=pools)]
    failed = [
        (t.task_id, result.reason)
        for t in solved
        if not (result := grade(t, answer_line(reference.solve(t, df)))).correct
    ]
    failed += [
        (t.task_id, result.reason)
        for t in COMMITTED
        if not (result := grade(t, answer_line(t.reference))).correct
    ]
    assert not failed, failed


def test_every_committed_top_products_code_is_one_the_grader_can_read():
    codes = [c for t in COMMITTED if t.template == "top_products" for c in t.reference["products"]]
    assert codes
    assert all(STOCK_CODE.fullmatch(code) for code in codes)
