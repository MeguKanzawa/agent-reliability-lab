"""Checks that the day-1 contract files and the sample fixtures agree with each other.

When Person A implements arl.data.queries, test_queries_reproduce_recorded_results stops
skipping and checks the real functions against tests/fixtures/tool_results_sample.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from arl.agents.tools import RENAMES, args_model
from arl.data import queries
from arl.data.loader import load_raw
from arl.data.processor import clean
from arl.data.tasks import TEMPLATES, Task, load_tasks

FIXTURES = Path(__file__).parent / "fixtures"
TASKS = load_tasks(FIXTURES / "tasks_sample.jsonl")
RECORDED = json.loads((FIXTURES / "tool_results_sample.json").read_text())
RESULT_TYPES = {
    "get_invoice": queries.Invoice,
    "get_product_sales": queries.ProductSales,
    "get_customer_orders": queries.CustomerOrders,
    "get_top_products": queries.TopProducts,
}
PARAMETER_NAMES = {
    name for renames in RENAMES.values() for pair in renames.items() for name in pair
}


def recorded_result(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    for record in RECORDED:
        if record["tool"] == tool and record["args"] == args:
            return record["result"]
    raise KeyError((tool, args))


def all_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in all_keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in all_keys(v)}
    return set()


# --- sample tasks -------------------------------------------------------------------------


def test_sample_tasks_cover_every_template_once():
    assert sorted(task.template for task in TASKS) == sorted(TEMPLATES)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
def test_sample_task_args_are_valid_v1_calls(task):
    for tool, args in task.args.items():
        args_model(tool, "v1").model_validate(args)


def test_load_tasks_skips_blank_lines(tmp_path):
    path = tmp_path / "tasks.jsonl"
    line = (FIXTURES / "tasks_sample.jsonl").read_text().splitlines()[0]
    path.write_text(f"\n{line}\n\n")
    assert [t.task_id for t in load_tasks(path)] == ["sample-invoice_total"]


def test_load_tasks_names_the_bad_line(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text('{"task_id": "t1"}\n')
    with pytest.raises(ValueError, match="line 1"):
        load_tasks(path)


def test_load_tasks_rejects_broken_json(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text("{not json\n")
    with pytest.raises(ValueError, match="line 1"):
        load_tasks(path)


def test_load_tasks_rejects_repeated_ids(tmp_path):
    path = tmp_path / "tasks.jsonl"
    line = (FIXTURES / "tasks_sample.jsonl").read_text().splitlines()[0]
    path.write_text(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="line 2.*repeats"):
        load_tasks(path)


def test_task_is_immutable():
    with pytest.raises(Exception, match="frozen"):
        TASKS[0].prompt = "changed"
    assert isinstance(TASKS[0], Task)


# --- recorded tool results ----------------------------------------------------------------


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
def test_every_sample_task_call_has_a_recorded_result(task):
    for tool, args in task.args.items():
        recorded_result(tool, args)


def test_recorded_results_have_the_contract_keys():
    for record in RECORDED:
        result_type = RESULT_TYPES[record["tool"]]
        assert set(record["result"]) == result_type.__required_keys__, record["tool"]


def test_recorded_results_never_use_parameter_names_as_keys():
    for record in RECORDED:
        assert not all_keys(record["result"]) & PARAMETER_NAMES, record["tool"]


def test_references_match_the_recorded_results():
    by_id = {task.task_id: task for task in TASKS}
    invoice = recorded_result("get_invoice", {"invoice_no": "559790"})
    assert by_id["sample-invoice_total"].reference == {"total_revenue": invoice["total_revenue"]}
    sales = recorded_result("get_product_sales", {"stock_code": "22090", "month": "2011-05"})
    assert by_id["sample-product_units"].reference == {"units_sold": sales["units_sold"]}
    top = recorded_result("get_top_products", {"month": "2011-10", "k": 3})
    assert by_id["sample-top_products"].reference["products"] == [
        p["product"] for p in top["products"]
    ]
    orders = recorded_result("get_customer_orders", {"customer_id": "14298"})
    assert by_id["sample-customer_orders"].reference == {
        "invoices": orders["invoices"],
        "total_spend": orders["total_spend"],
    }
    task = by_id["sample-invoice_customer"]
    first = recorded_result("get_invoice", task.args["get_invoice"])
    assert task.args["get_customer_orders"] == {"customer_id": first["customer"]}
    second = recorded_result("get_customer_orders", task.args["get_customer_orders"])
    assert task.reference == {"country": second["country"], "total_spend": second["total_spend"]}


@pytest.fixture(scope="module")
def clean_fixture():
    return clean(load_raw(FIXTURES / "retail_sample.csv"))[0]


@pytest.mark.parametrize("record", RECORDED, ids=lambda r: f"{r['tool']}-{r['args']}")
def test_queries_reproduce_recorded_results(clean_fixture, record):
    function = getattr(queries, record["tool"])
    try:
        result = function(clean_fixture, **record["args"])
    except NotImplementedError:
        pytest.skip("arl.data.queries is still a stub")
    assert json.loads(json.dumps(result)) == record["result"]
