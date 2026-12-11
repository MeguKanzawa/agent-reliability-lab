"""Tests for arl.models.base: tool-call parsing, cost, tool formats and message builders."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from arl.models.base import (
    ModelAdapter,
    ModelTurn,
    ToolCall,
    ToolSpec,
    assistant_message,
    system_message,
    to_json,
    tool_message,
    user_message,
)

SPEC = ToolSpec(
    name="get_invoice",
    description="Look up one invoice.",
    parameters={
        "type": "object",
        "properties": {"invoice_no": {"type": "string"}},
        "required": ["invoice_no"],
        "additionalProperties": False,
    },
)


class PricedAdapter(ModelAdapter):
    def complete(self, messages, tools):  # pragma: no cover - never called here
        raise AssertionError


# --- parse_tool_call ----------------------------------------------------------------------


def test_parse_tool_call_reads_json_string():
    call = ModelAdapter.parse_tool_call("c1", "get_invoice", '{"invoice_no": "536365"}')
    assert call == ToolCall("c1", "get_invoice", {"invoice_no": "536365"})


def test_parse_tool_call_accepts_parsed_dict():
    call = ModelAdapter.parse_tool_call("c1", "get_invoice", {"invoice_no": "536365"})
    assert call.arguments == {"invoice_no": "536365"}
    assert call.parse_error is None


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_parse_tool_call_treats_empty_as_no_arguments(raw):
    call = ModelAdapter.parse_tool_call("c1", "get_invoice", raw)
    assert call.arguments == {}
    assert call.parse_error is None


def test_parse_tool_call_flags_broken_json():
    call = ModelAdapter.parse_tool_call("c1", "get_invoice", '{"invoice_no": "5363')
    assert call.arguments == {}
    assert "not valid JSON" in call.parse_error


def test_parse_tool_call_flags_non_object_json():
    call = ModelAdapter.parse_tool_call("c1", "get_invoice", '["536365"]')
    assert call.arguments == {}
    assert "must be a JSON object" in call.parse_error


# --- cost ---------------------------------------------------------------------------------


def test_cost_uses_per_million_token_prices():
    adapter = PricedAdapter("gpt", "gpt-x", usd_per_mtok=(0.10, 0.50))
    turn = ModelTurn("", input_tokens=2_000_000, output_tokens=1_000_000)
    assert adapter.cost(turn) == pytest.approx(0.70)


def test_cost_is_none_without_a_price():
    adapter = PricedAdapter("qwen", "Qwen/Qwen3.5-4B")
    assert adapter.cost(ModelTurn("", input_tokens=10, output_tokens=10)) is None


def test_adapter_keeps_names():
    adapter = PricedAdapter("qwen3.5-4b", "Qwen/Qwen3.5-4B")
    assert (adapter.name, adapter.model_id) == ("qwen3.5-4b", "Qwen/Qwen3.5-4B")


# --- tool formats -------------------------------------------------------------------------


def test_to_chat_tool_format():
    tool = SPEC.to_chat_tool()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "get_invoice"
    assert tool["function"]["parameters"] == SPEC.parameters
    assert "strict" not in tool["function"]
    assert SPEC.to_chat_tool(strict=True)["function"]["strict"] is True


def test_to_responses_tool_format():
    tool = SPEC.to_responses_tool(strict=True)
    assert tool == {
        "type": "function",
        "name": "get_invoice",
        "description": "Look up one invoice.",
        "parameters": SPEC.parameters,
        "strict": True,
    }


# --- messages -----------------------------------------------------------------------------


def test_simple_messages():
    assert system_message("be brief") == {"role": "system", "content": "be brief"}
    assert user_message("hi") == {"role": "user", "content": "hi"}


def test_assistant_message_with_tool_calls():
    turn = ModelTurn("", [ToolCall("c1", "get_invoice", {"invoice_no": "536365"})])
    message = assistant_message(turn)
    assert message["content"] is None
    [call] = message["tool_calls"]
    assert call["id"] == "c1"
    assert call["function"]["name"] == "get_invoice"
    assert json.loads(call["function"]["arguments"]) == {"invoice_no": "536365"}


def test_assistant_message_echoes_broken_arguments_as_empty_object():
    turn = ModelTurn("", [ToolCall("c1", "get_invoice", {}, parse_error="bad JSON")])
    assert assistant_message(turn)["tool_calls"][0]["function"]["arguments"] == "{}"


def test_assistant_message_without_tool_calls_keeps_text():
    message = assistant_message(ModelTurn("ANSWER: 42"))
    assert message == {"role": "assistant", "content": "ANSWER: 42"}


def test_tool_message_serializes_content():
    message = tool_message("c1", {"total_revenue": 326.4})
    assert message == {"role": "tool", "tool_call_id": "c1", "content": '{"total_revenue": 326.4}'}


def test_to_json_handles_numpy_and_pandas_values():
    value = {
        "units": np.int64(70),
        "revenue": np.float64(190.5),
        "when": pd.Timestamp("2011-05-01 09:00"),
        "day": datetime(2011, 5, 1),
    }
    assert json.loads(to_json(value)) == {
        "units": 70,
        "revenue": 190.5,
        "when": "2011-05-01T09:00:00",
        "day": "2011-05-01T00:00:00",
    }


def test_to_json_rejects_unknown_objects():
    with pytest.raises(TypeError, match="not JSON serializable"):
        to_json({"x": object()})
