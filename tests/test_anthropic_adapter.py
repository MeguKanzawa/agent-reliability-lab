"""Tests for arl.models.anthropic_adapter, on real Fable 5.2 replies.

tests/fixtures/anthropic_responses/ holds replies recorded from the live API on 2026-12-15.
tool_call.json is from `scripts/smoke_test.py --model fable-5.2 --record`. The other three are
one trial of the sample task invoice_customer (effort "max", so the model thinks first): a
thinking block and a tool call, a second tool call, then the answer. Refusals and parallel
calls are built from them in the tests.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from anthropic.types import Message, RefusalStopDetails, TextBlock

from arl.agents.prompts import build_system_prompt
from arl.agents.registry import ToolRegistry, recorded_handlers
from arl.agents.runner import AgentRunner
from arl.agents.tools import tool_specs
from arl.data.loader import PROJECT_ROOT
from arl.models.anthropic_adapter import AnthropicAdapter, json_object, messages_api_tool
from arl.models.base import (
    InfraError,
    assistant_message,
    system_message,
    tool_message,
    user_message,
)
from arl.storage.schema import StopReason

RESPONSES = Path(__file__).parent / "fixtures" / "anthropic_responses"
SAMPLE_TOOLS = Path(__file__).parent / "fixtures" / "tool_results_sample.json"
TOOLS = tool_specs("v2")
SYSTEM = "You are a retail analytics assistant."
QUESTION = (
    "Which country is the customer on invoice 567855 from, and what is that customer's total spend?"
)
MESSAGES = [system_message(SYSTEM), user_message(QUESTION)]
TRIAL = ("thinking_tool_call.json", "second_tool_call.json", "final_answer.json")
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def recorded(name: str) -> Message:
    return Message.model_validate(json.loads((RESPONSES / name).read_text()))


class FakeClient:
    """Stands in for anthropic.Anthropic: returns the prepared replies in order, or raises."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def adapter_for(*replies, **kwargs) -> tuple[AnthropicAdapter, FakeClient]:
    client = FakeClient(*replies)
    return AnthropicAdapter(client=client, **kwargs), client


def with_tool_uses(*inputs: dict) -> Message:
    """The recorded tool call reply, with one tool_use block per input."""
    reply = recorded("tool_call.json")
    block = reply.content[0]
    blocks = [
        block.model_copy(update={"id": f"toolu_{n}", "input": args})
        for n, args in enumerate(inputs)
    ]
    return reply.model_copy(update={"content": blocks})


# --- parsing ------------------------------------------------------------------------------


def test_parses_a_recorded_tool_call():
    adapter, _ = adapter_for(recorded("tool_call.json"))
    turn = adapter.complete(MESSAGES, TOOLS)
    [call] = turn.tool_calls
    assert (call.id, call.name, call.arguments) == (
        "toolu_01Dq9EYsq5PeezbkHqo2Z9uf",
        "get_invoice",
        {"invoice_number": "559790"},
    )
    assert call.parse_error is None
    assert turn.text == ""
    assert (turn.input_tokens, turn.output_tokens) == (1276, 54)
    assert turn.latency_s >= 0


def test_skips_the_thinking_block():
    turn = adapter_for(recorded("thinking_tool_call.json"))[0].complete(MESSAGES, TOOLS)
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [
        ("get_invoice", {"invoice_number": "567855"})
    ]
    assert turn.text == ""
    assert (turn.input_tokens, turn.output_tokens) == (1289, 106)  # thinking is output


def test_parses_a_recorded_final_answer():
    turn = adapter_for(recorded("final_answer.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls == []
    assert turn.text.startswith("Invoice 567855 was placed by customer 13220")
    assert turn.text.endswith("ANSWER: United Kingdom | 92.80")


def test_parses_parallel_tool_calls_in_order():
    reply = with_tool_uses({"invoice_number": "567855"}, {"customer_number": "13220"})
    turn = adapter_for(reply)[0].complete(MESSAGES, TOOLS)
    assert [(c.id, c.arguments) for c in turn.tool_calls] == [
        ("toolu_0", {"invoice_number": "567855"}),
        ("toolu_1", {"customer_number": "13220"}),
    ]


def test_keeps_a_stale_name_for_the_registry_to_reject():
    turn = adapter_for(with_tool_uses({"invoice_no": "559790"}))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls[0].arguments == {"invoice_no": "559790"}


def test_joins_text_blocks_on_new_lines():
    reply = recorded("final_answer.json")
    reply.content = [
        TextBlock(type="text", text="Found it."),
        TextBlock(type="text", text="ANSWER: 1"),
    ]
    assert adapter_for(reply)[0].complete(MESSAGES, TOOLS).text == "Found it.\nANSWER: 1"


@pytest.mark.parametrize(
    ("category", "text"), [("cyber", "[refused: cyber]"), (None, "[refused: no category]")]
)
def test_a_refusal_is_an_answer_that_says_so(category, text):
    reply = recorded("final_answer.json")
    reply.stop_reason = "refusal"
    reply.stop_details = RefusalStopDetails(type="refusal", category=category, explanation="x")
    turn = adapter_for(reply)[0].complete(MESSAGES, TOOLS)
    assert (turn.text, turn.tool_calls) == (text, [])
    assert (turn.input_tokens, turn.output_tokens) == (1808, 72)  # still paid for


def test_a_refusal_drops_its_tool_calls():
    reply = recorded("tool_call.json")
    reply.stop_reason = "refusal"
    assert adapter_for(reply)[0].complete(MESSAGES, TOOLS).tool_calls == []


def test_cached_input_tokens_count_as_input():
    reply = recorded("tool_call.json")
    reply.usage.cache_creation_input_tokens = 20
    reply.usage.cache_read_input_tokens = 100
    assert adapter_for(reply)[0].complete(MESSAGES, TOOLS).input_tokens == 1276 + 120


def test_keeps_the_last_raw_response():
    reply = recorded("tool_call.json")
    adapter, _ = adapter_for(reply)
    adapter.complete(MESSAGES, TOOLS)
    assert adapter.last_response is reply


# --- the request --------------------------------------------------------------------------


def test_sends_the_conversation_in_the_messages_api_shape():
    adapter, client = adapter_for(recorded("tool_call.json"))
    adapter.complete(MESSAGES, TOOLS)
    [request] = client.requests
    assert request == {
        "model": "claude-fable-5-2",
        "max_tokens": 16000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": QUESTION}],
        "tools": [messages_api_tool(tool) for tool in TOOLS],
        "tool_choice": {"type": "auto"},
        "output_config": {"effort": "low"},
    }  # no temperature, top_p, top_k or thinking: Fable 5.2 rejects them


def test_tools_keep_their_schema_and_are_not_strict():
    spec = TOOLS[0]
    tool = messages_api_tool(spec)
    assert tool == {
        "name": spec.name,
        "description": spec.description,
        "input_schema": spec.parameters,
    }
    assert "strict" not in tool  # no forced schema: the registry validates calls


def test_without_a_system_message_sends_no_system():
    adapter, client = adapter_for(recorded("tool_call.json"))
    adapter.complete([user_message(QUESTION)], TOOLS)
    assert "system" not in client.requests[0]


def test_effort_and_max_tokens_are_settings():
    adapter, client = adapter_for(recorded("tool_call.json"), effort="high", max_tokens=2048)
    adapter.complete(MESSAGES, TOOLS)
    assert (client.requests[0]["output_config"], client.requests[0]["max_tokens"]) == (
        {"effort": "high"},
        2048,
    )


def test_a_trial_sends_each_reply_back_exactly_as_the_api_sent_it():
    adapter, client = adapter_for(*(recorded(name) for name in TRIAL))
    messages = list(MESSAGES)
    first = adapter.complete(messages, TOOLS)
    messages += [
        assistant_message(first),
        tool_message(first.tool_calls[0].id, {"customer": "13220"}),
    ]
    second = adapter.complete(messages, TOOLS)
    messages += [assistant_message(second), tool_message(second.tool_calls[0].id, {"orders": 1})]
    adapter.complete(messages, TOOLS)

    sent = client.requests[2]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert sent[1]["content"] == recorded("thinking_tool_call.json").content
    assert sent[1]["content"][0].type == "thinking"  # unchanged, signature included
    assert sent[3]["content"] == recorded("second_tool_call.json").content
    assert sent[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": first.tool_calls[0].id,
            "content": '{"customer": "13220"}',
        }
    ]
    # Append-only: every request starts with the one before it, so no thinking block is
    # sent back after an edit to the turns before it.
    assert client.requests[1]["messages"] == sent[:3]
    assert all(request["system"] == SYSTEM for request in client.requests)


def test_tool_results_of_one_turn_go_back_in_one_user_message():
    adapter, client = adapter_for(recorded("final_answer.json"))
    reply = {
        "role": "assistant",
        "content": "Let me look.",
        "tool_calls": [
            {
                "id": "a",
                "type": "function",
                "function": {"name": "get_invoice", "arguments": '{"invoice_number": "567855"}'},
            },
            {
                "id": "b",
                "type": "function",
                "function": {"name": "get_customer_orders", "arguments": "{broken"},
            },
        ],
    }
    adapter.complete(
        [*MESSAGES, reply, tool_message("a", {"x": 1}), tool_message("b", "error")], TOOLS
    )
    assert client.requests[0]["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look."},
                {
                    "type": "tool_use",
                    "id": "a",
                    "name": "get_invoice",
                    "input": {"invoice_number": "567855"},
                },
                {"type": "tool_use", "id": "b", "name": "get_customer_orders", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": '{"x": 1}'},
                {"type": "tool_result", "tool_use_id": "b", "content": '"error"'},
            ],
        },
    ]


def test_a_new_conversation_forgets_the_last_one():
    adapter, _ = adapter_for(recorded("tool_call.json"), recorded("final_answer.json"))
    adapter.complete(MESSAGES, TOOLS)
    assert list(adapter.replies) == [("toolu_01Dq9EYsq5PeezbkHqo2Z9uf",)]
    adapter.complete(MESSAGES, TOOLS)  # the next trial starts over
    assert adapter.replies == {}


@pytest.mark.parametrize(
    ("arguments", "parsed"),
    [('{"limit": 3}', {"limit": 3}), ("{broken", {}), ("[1, 2]", {}), ("", {}), (None, {})],
)
def test_json_object(arguments, parsed):
    assert json_object(arguments) == parsed


# --- the whole trial ----------------------------------------------------------------------


def test_the_recorded_trial_runs_through_the_runner():
    adapter, client = adapter_for(*(recorded(name) for name in TRIAL), usd_per_mtok=(8.0, 40.0))
    registry = ToolRegistry(recorded_handlers(SAMPLE_TOOLS), shown="v2", enforced="v2")
    trace = AgentRunner(adapter, registry).run(QUESTION, system_prompt=build_system_prompt())
    assert trace.stop_reason is StopReason.ANSWERED
    assert trace.final_answer.endswith("ANSWER: United Kingdom | 92.80")
    assert [(c.name, c.valid) for c in trace.tool_calls] == [
        ("get_invoice", True),
        ("get_customer_orders", True),
    ]
    assert (trace.model_calls, trace.input_tokens, trace.output_tokens) == (3, 4806, 233)
    assert trace.cost_usd == pytest.approx((4806 * 8 + 233 * 40) / 1_000_000)
    assert len(client.requests[2]["messages"]) == 5


def test_cost_uses_the_price_per_million_tokens():
    adapter, _ = adapter_for(recorded("final_answer.json"), usd_per_mtok=(8.0, 40.0))
    turn = adapter.complete(MESSAGES, TOOLS)
    assert adapter.cost(turn) == pytest.approx((1808 * 8 + 72 * 40) / 1_000_000)


# --- the client ---------------------------------------------------------------------------


def test_builds_a_real_client_that_retries_by_itself():
    adapter = AnthropicAdapter(api_key="test-key", timeout_s=30)
    assert isinstance(adapter.client, anthropic.Anthropic)
    assert (adapter.client.api_key, adapter.client.max_retries, adapter.client.timeout) == (
        "test-key",
        2,
        30,
    )


def test_passes_another_api_url_on():
    adapter = AnthropicAdapter(api_key="test-key", base_url="http://proxy:8080")
    assert str(adapter.client.base_url).rstrip("/") == "http://proxy:8080"


def test_an_empty_key_lets_the_sdk_find_one(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-the-environment")
    assert AnthropicAdapter(api_key="").client.api_key == "from-the-environment"


# --- infra errors -------------------------------------------------------------------------


def status_error(cls, status: int):
    response = httpx2.Response(status, request=REQUEST, json={"error": {"message": "x"}})
    return cls(f"Error code: {status}", response=response, body=None)


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APITimeoutError(request=REQUEST),
        anthropic.APIConnectionError(request=REQUEST),
        status_error(anthropic.RateLimitError, 429),
        status_error(anthropic.InternalServerError, 500),
        status_error(anthropic.OverloadedError, 529),
    ],
    ids=["timeout", "connection", "429", "500", "529"],
)
def test_server_failures_become_infra_errors(error):
    adapter, _ = adapter_for(error)
    with pytest.raises(InfraError, match=type(error).__name__):
        adapter.complete(MESSAGES, TOOLS)


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.BadRequestError, 400),
        status_error(anthropic.AuthenticationError, 401),
    ],
    ids=["400", "401"],
)
def test_our_mistakes_are_not_hidden_as_infra(error):
    adapter, _ = adapter_for(error)
    with pytest.raises(type(error)):
        adapter.complete(MESSAGES, TOOLS)


def test_an_unreachable_api_is_an_infra_error():
    adapter = AnthropicAdapter(
        api_key="test-key", base_url="http://127.0.0.1:9", timeout_s=2, max_retries=0
    )  # nothing listens on port 9
    with pytest.raises(InfraError, match="APIConnectionError"):
        adapter.complete(MESSAGES, TOOLS)


def test_the_model_catalog_builds_this_adapter():
    from arl.experiments.config import build_adapter, load_models

    env = {"ANTHROPIC_API_KEY": "test-key"}
    adapter = build_adapter("fable-5.2", load_models()["fable-5.2"], env)
    assert isinstance(adapter, AnthropicAdapter)
    assert (adapter.name, adapter.model_id, adapter.usd_per_mtok) == (
        "fable-5.2",
        "claude-fable-5-2",
        (8.0, 40.0),
    )
    assert (adapter.effort, adapter.max_tokens) == ("low", 16000)
    assert (adapter.client.api_key, adapter.client.timeout) == ("test-key", 300)


# --- scripts/smoke_test.py ----------------------------------------------------------------


def test_smoke_test_records_a_reply(monkeypatch, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "smoke_test", PROJECT_ROOT / "scripts" / "smoke_test.py"
    )
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    adapter, client = adapter_for(recorded("tool_call.json"))
    monkeypatch.setattr(smoke, "build_adapter", lambda name, settings: adapter)
    monkeypatch.setattr(smoke, "load_dotenv", lambda: None)
    saved = tmp_path / "live_tool_call.json"

    assert smoke.main(["--model", "fable-5.2", "--record", str(saved)]) == 0
    assert 'tool call: get_invoice({"invoice_number": "559790"})' in capsys.readouterr().out
    shown = {tool["name"]: tool for tool in client.requests[0]["tools"]}
    assert "invoice_number" in shown["get_invoice"]["input_schema"]["properties"]
    assert Message.model_validate(json.loads(saved.read_text())) == recorded("tool_call.json")
