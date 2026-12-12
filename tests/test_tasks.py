"""Tests for task generation (arl.data.task_builder), the reference solver (arl.data.reference)
and the committed task files in data/.

The builder and solver run on the fixture, so CI needs no raw data. The committed files are
checked for shape, balance and leaks; scripts/build_tasks.py already ran the solver on them
against the full data before writing them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from arl.agents.tools import args_model
from arl.data import reference, task_builder
from arl.data.loader import load_raw
from arl.data.processor import clean
from arl.data.task_builder import LAST_FULL_MONTH, Pools, build_tasks, shared_values, split_pools
from arl.data.tasks import TEMPLATES, Task, load_tasks

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
TASK_FILES = {
    "pilot": (ROOT / "data" / "tasks_pilot.jsonl", 20),
    "final": (ROOT / "data" / "tasks_final.jsonl", 100),
}
DOC = task_builder.doc_values()


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return clean(load_raw(FIXTURES / "retail_sample.csv"))[0]


@pytest.fixture(scope="module")
def everything(df) -> Pools:
    """One pool holding every usable fixture value."""
    return split_pools(df, pilot_share=0, pilot_months=0)[1]


@pytest.fixture(scope="module")
def fixture_tasks(df, everything) -> list[Task]:
    return build_tasks(df, "fx", 3, seed=1, pools=everything)


def clean_rows(*rows: dict) -> pd.DataFrame:
    """A clean DataFrame from raw-format rows, each a dict of overrides on a valid row."""
    base = {
        "InvoiceNo": "540001",
        "StockCode": "22000",
        "Description": "MUG",
        "Quantity": 1,
        "InvoiceDate": "2011-03-01 10:00:00",
        "UnitPrice": 1.0,
        "CustomerID": 12000.0,
        "Country": "France",
    }
    return clean(pd.DataFrame([{**base, **row} for row in rows]))[0]


# --- reference solver ---------------------------------------------------------------------


def test_solver_answers_the_sample_tasks(df):
    sample = load_tasks(FIXTURES / "tasks_sample.jsonl")
    for task in sample:
        assert reference.solve(task, df) == task.reference, task.task_id
    assert reference.check(sample, df) == []


def test_check_reports_a_wrong_reference(df):
    task = load_tasks(FIXTURES / "tasks_sample.jsonl")[0]
    wrong = task.model_copy(update={"reference": {"total_revenue": 1.0}})
    assert "solver" in reference.check([wrong], df)[0]


def test_check_reports_an_unknown_id(df):
    task = load_tasks(FIXTURES / "tasks_sample.jsonl")[0]
    missing = task.model_copy(update={"args": {"get_invoice": {"invoice_no": "999999"}}})
    assert "No invoice" in reference.check([missing], df)[0]


def test_check_reports_a_second_call_for_the_wrong_customer(df):
    task = next(t for t in load_tasks(FIXTURES / "tasks_sample.jsonl") if "invoice_c" in t.task_id)
    args = {**task.args, "get_customer_orders": {"customer_id": "14298"}}
    problems = reference.check([task.model_copy(update={"args": args})], df)
    assert any("not the invoice's customer" in p for p in problems)


def test_solver_rejects_invoice_without_customer(df):
    invoice_no = df.loc[df["CustomerID"].isna(), "InvoiceNo"].iloc[0]
    task = Task(
        task_id="t",
        template="invoice_customer",
        prompt="?",
        args={"get_invoice": {"invoice_no": invoice_no}},
        reference={},
        grader="fields",
    )
    with pytest.raises(ValueError, match="no customer"):
        reference.solve(task, df)


def test_solver_rejects_unknown_template(df):
    task = Task(task_id="t", template="nope", prompt="?", args={}, reference={}, grader="x")
    with pytest.raises(ValueError, match="unknown template"):
        reference.solve(task, df)


# --- candidates ---------------------------------------------------------------------------


def test_invoice_candidates_need_two_lines():
    df = clean_rows({"StockCode": "22000"}, {"StockCode": "22001"}, {"InvoiceNo": "540002"})
    table = task_builder.invoice_candidates(df)
    assert table["InvoiceNo"].tolist() == ["540001"]
    assert table["total_revenue"].tolist() == [2.0]


def test_customer_candidates_skip_customers_in_two_countries():
    df = clean_rows(
        {},
        {"InvoiceNo": "540002", "Country": "Spain"},
        {"InvoiceNo": "540003", "CustomerID": 12001.0},
    )
    assert task_builder.customer_candidates(df)["CustomerID"].tolist() == ["12001"]


def test_product_month_candidates_skip_partial_and_doc_months():
    df = clean_rows(
        {"InvoiceDate": "2011-12-05 10:00:00"},
        {"InvoiceNo": "540002", "InvoiceDate": "2011-05-05 10:00:00"},
        {"InvoiceNo": "540003", "InvoiceDate": "2011-06-05 10:00:00"},
    )
    assert task_builder.product_month_candidates(df)["Month"].tolist() == ["2011-06"]


def test_top_product_candidates_skip_ties_at_the_cut():
    # Revenues 5, 3, 3, 1: k=2 cuts between two 3s (ambiguous); k=3 cuts between 3 and 1.
    df = clean_rows(
        {"StockCode": "22001", "UnitPrice": 5.0},
        {"StockCode": "22002", "UnitPrice": 3.0},
        {"StockCode": "22003", "UnitPrice": 3.0},
        {"StockCode": "22004", "UnitPrice": 1.0},
    )
    table = task_builder.top_product_candidates(df)
    assert table["k"].tolist() == [3]
    assert table["products"].iloc[0] == ["22001", "22002", "22003"]


# --- pools and task sets ------------------------------------------------------------------


def test_split_pools_are_disjoint_and_skip_doc_values(df):
    pilot, final = split_pools(df)
    for pool in ("invoices", "products", "customers", "months"):
        a, b = getattr(pilot, pool), getattr(final, pool)
        assert not a & b, pool
        assert not (a | b) & DOC[pool], pool
    assert len(pilot.months) == 3
    assert max(pilot.months | final.months) <= LAST_FULL_MONTH


def test_build_tasks_makes_n_per_template(fixture_tasks):
    counts = pd.Series([t.template for t in fixture_tasks]).value_counts()
    assert counts.to_dict() == dict.fromkeys(TEMPLATES, 3)
    assert len({t.task_id for t in fixture_tasks}) == len(fixture_tasks)


def test_built_tasks_agree_with_the_solver(df, fixture_tasks):
    assert reference.check(fixture_tasks, df) == []


def test_built_tasks_are_valid_v1_calls(fixture_tasks):
    for task in fixture_tasks:
        for tool, args in task.args.items():
            args_model(tool, "v1").model_validate(args)


def test_built_tasks_never_reuse_a_value_within_the_set(fixture_tasks):
    invoices = [a["invoice_no"] for t in fixture_tasks for a in [t.args.get("get_invoice")] if a]
    customers = [
        a["customer_id"] for t in fixture_tasks for a in [t.args.get("get_customer_orders")] if a
    ]
    assert len(invoices) == len(set(invoices))
    assert len(customers) == len(set(customers))


def test_build_tasks_is_deterministic(df, everything, fixture_tasks):
    assert build_tasks(df, "fx", 3, seed=1, pools=everything) == fixture_tasks
    assert build_tasks(df, "fx", 3, seed=2, pools=everything) != fixture_tasks


def test_build_tasks_only_uses_its_pools(df, everything):
    pilot, final = split_pools(df, pilot_share=0.5, pilot_months=4)
    a = build_tasks(df, "a", 1, seed=1, pools=pilot)
    b = build_tasks(df, "b", 1, seed=1, pools=final)
    assert all(not values for values in shared_values(a, b).values())


def test_build_tasks_raises_when_candidates_run_out(df, everything):
    with pytest.raises(ValueError, match="candidates"):
        build_tasks(df, "fx", 500, seed=1, pools=everything)


def test_shared_values_finds_a_leak(fixture_tasks):
    assert shared_values(fixture_tasks[:1], fixture_tasks[:1])["invoices"]


def test_to_jsonl_round_trips(tmp_path, fixture_tasks):
    path = tmp_path / "tasks.jsonl"
    path.write_text(task_builder.to_jsonl(fixture_tasks))
    assert load_tasks(path) == fixture_tasks


# --- the committed task files -------------------------------------------------------------


@pytest.fixture(scope="module")
def committed() -> dict[str, list[Task]]:
    return {name: load_tasks(path) for name, (path, _) in TASK_FILES.items()}


@pytest.mark.parametrize("name", TASK_FILES)
def test_committed_files_are_balanced(committed, name):
    tasks, expected = committed[name], TASK_FILES[name][1]
    assert len(tasks) == expected
    counts = pd.Series([t.template for t in tasks]).value_counts()
    assert counts.to_dict() == dict.fromkeys(TEMPLATES, expected // len(TEMPLATES))


def test_committed_files_share_no_values(committed):
    assert all(not v for v in shared_values(committed["pilot"], committed["final"]).values())


@pytest.mark.parametrize("name", TASK_FILES)
def test_committed_files_avoid_doc_values_and_partial_month(committed, name):
    used = task_builder.used_values(committed[name])
    for pool, values in DOC.items():
        assert not used[pool] & values, pool
    months = [args["month"] for t in committed[name] for args in t.args.values() if "month" in args]
    assert max(months) <= LAST_FULL_MONTH


@pytest.mark.parametrize("name", TASK_FILES)
def test_committed_tasks_are_valid_v1_calls(committed, name):
    for task in committed[name]:
        assert task.task_id.startswith(f"{name}-{task.template}-")
        for tool, args in task.args.items():
            args_model(tool, "v1").model_validate(args)
