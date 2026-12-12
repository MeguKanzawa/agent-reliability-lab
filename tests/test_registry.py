"""Tests for arl.agents.registry: validation, structured errors and handlers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from arl.agents.registry import (
    ToolRegistry,
    ToolValidationError,
    query_handlers,
    recorded_handlers,
)
from arl.agents.tools import TOOL_NAMES
from arl.data import queries
from arl.models.base import ModelAdapter, ToolCall

RECORDED = Path(__file__).parent / "fixtures" / "tool_results_sample.json"


class SpyHandlers(dict):
    """Handlers that record their calls and return a fixed result."""

    def __init__(self):
        super().__init__({name: self._make(name) for name in TOOL_NAMES})
        self.calls: list[tuple[str, dict]] = []

    def _make(self, name):
        def handler(**arguments):
            self.calls.append((name, arguments))
            return {"ok": name}

        return handler


@pytest.fixture
def spy():
    return SpyHandlers()


@pytest.fixture
def registry(spy):
    """A STRESS/RECOVERY registry: v2 shown and enforced."""
    return ToolRegistry(spy, shown="v2")


# --- valid calls --------------------------------------------------------------------------


def test_valid_v1_call_runs_the_handler(spy):
    result = ToolRegistry(spy).execute(ToolCall("c1", "get_invoice", {"invoice_no": "559790"}))
    assert result == {"ok": "get_invoice"}
    assert spy.calls == [("get_invoice", {"invoice_no": "559790"})]


def test_valid_v2_call_reaches_the_handler_with_v1_names(registry, spy):
    registry.execute(ToolCall("c1", "get_top_products", {"month": "2011-10", "limit": 3}))
    assert spy.calls == [("get_top_products", {"month": "2011-10", "k": 3})]


def test_unknown_id_is_a_not_found_result_not_an_error():
    def not_found(**_):
        raise LookupError("invoice 999999 not found")

    handlers = {name: not_found for name in TOOL_NAMES}
    result = ToolRegistry(handlers).execute(ToolCall("c1", "get_invoice", {"invoice_no": "999999"}))
    assert result == {"error": "not_found", "message": "invoice 999999 not found"}


def test_other_handler_errors_propagate():
    def broken(**_):
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        ToolRegistry({n: broken for n in TOOL_NAMES}).execute(
            ToolCall("c1", "get_customer_orders", {"customer_id": "14298"})
        )


# --- invalid calls (slide 13) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("get_invoice", {"invoice_no": "559790"}),  # stale name
        ("get_top_products", {"month": "2011-10", "limit": 0}),  # out of range
        ("get_invoice", {"invoice_number": 559790}),  # wrong type
        ("get_invoice", {"invoice_number": "559790", "x": 1}),  # extra field
    ],
    ids=["stale-name", "out-of-range", "wrong-type", "extra-field"],
)
def test_invalid_args_rejected(registry, spy, tool, args):
    with pytest.raises(ToolValidationError) as info:
        registry.execute(ToolCall("c1", tool, args))
    assert info.value.kind == "invalid_arguments"
    assert spy.calls == []  # the handler never ran


def test_stale_name_feedback_names_the_problem_and_the_expected_fields(registry):
    with pytest.raises(ToolValidationError) as info:
        registry.execute(ToolCall("c1", "get_invoice", {"invoice_no": "559790"}))
    feedback = info.value.feedback()
    assert feedback["error"] == "invalid_arguments"
    assert feedback["tool"] == "get_invoice"
    assert "unexpected argument 'invoice_no'" in feedback["problems"]
    assert "missing required argument 'invoice_number'" in feedback["problems"]
    assert list(feedback["expected_arguments"]) == ["invoice_number"]
    assert feedback["expected_arguments"]["invoice_number"]["type"] == "string"
    assert str(info.value) == "; ".join(feedback["problems"])


def test_out_of_range_feedback_quotes_the_rule(registry):
    with pytest.raises(ToolValidationError) as info:
        registry.execute(ToolCall("c1", "get_top_products", {"month": "2011-10", "limit": 0}))
    assert info.value.problems == ["argument 'limit': Input should be greater than or equal to 1"]


def test_unknown_tool_lists_the_available_tools(registry):
    with pytest.raises(ToolValidationError) as info:
        registry.execute(ToolCall("c1", "get_order_details", {"order_id": 1842}))
    feedback = info.value.feedback()
    assert info.value.kind == "unknown_tool"
    assert feedback["error"] == "unknown_tool"
    assert feedback["available_tools"] == list(TOOL_NAMES)
    assert "get_order_details" in feedback["problems"][0]


def test_broken_json_is_an_invalid_call(registry):
    call = ModelAdapter.parse_tool_call("c1", "get_invoice", '{"invoice_number": ')
    with pytest.raises(ToolValidationError, match="not valid JSON") as info:
        registry.execute(call)
    assert info.value.kind == "invalid_arguments"


# --- shown versus enforced ----------------------------------------------------------------


def test_specs_follow_the_shown_version(spy):
    shown = ToolRegistry(spy, shown="v1", enforced="v2").specs
    assert "invoice_no" in shown[0].parameters["properties"]


def test_validation_follows_the_enforced_version(spy):
    registry = ToolRegistry(spy, shown="v1", enforced="v2")  # option B: a stale client
    with pytest.raises(ToolValidationError):
        registry.execute(ToolCall("c1", "get_invoice", {"invoice_no": "559790"}))
    assert registry.validate(ToolCall("c2", "get_invoice", {"invoice_number": "559790"})) == {
        "invoice_no": "559790"
    }


def test_enforced_defaults_to_shown(spy):
    registry = ToolRegistry(spy, shown="v2")
    assert (registry.shown, registry.enforced) == ("v2", "v2")


def test_every_tool_needs_a_handler():
    with pytest.raises(ValueError, match="get_top_products"):
        ToolRegistry({name: dict for name in TOOL_NAMES[:-1]})


# --- handlers -----------------------------------------------------------------------------


def test_recorded_handlers_replay_recorded_results():
    registry = ToolRegistry(recorded_handlers(RECORDED), shown="v2")
    result = registry.execute(ToolCall("c1", "get_invoice", {"invoice_number": "559790"}))
    assert result["total_revenue"] == 326.4
    result["total_revenue"] = 0  # callers get a copy
    again = registry.execute(ToolCall("c2", "get_invoice", {"invoice_number": "559790"}))
    assert again["total_revenue"] == 326.4


def test_recorded_handlers_report_unrecorded_calls_as_not_found():
    registry = ToolRegistry(recorded_handlers(RECORDED))
    result = registry.execute(ToolCall("c1", "get_top_products", {"month": "2011-07", "k": 1}))
    assert result["error"] == "not_found"
    assert "k" not in result["message"].split()  # no parameter names in tool results


def test_query_handlers_bind_the_dataframe(monkeypatch):
    seen = {}

    def fake_get_invoice(df, invoice_no):
        seen["args"] = (df, invoice_no)
        return {"invoice": invoice_no}

    monkeypatch.setattr(queries, "get_invoice", fake_get_invoice)
    df = pd.DataFrame({"InvoiceNo": ["559790"]})
    handlers = query_handlers(df)
    assert set(handlers) == set(TOOL_NAMES)
    assert ToolRegistry(handlers).execute(ToolCall("c1", "get_invoice", {"invoice_no": "559790"}))
    assert seen["args"][0] is df
    assert seen["args"][1] == "559790"
