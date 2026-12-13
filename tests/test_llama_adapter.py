"""Tests for arl.models.llama_adapter, on response files in vLLM's Chat Completions format.

tests/fixtures/llama_responses/ is hand-written in the shape vLLM returns for Llama 3.2 with the
llama3_json parser. `scripts/smoke_test.py --record` saves a live reply; commit it there as
live_*.json and test_parses_every_recorded_live_reply runs on it too.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion

from arl.agents.tools import tool_specs
from arl.experiments.config import build_adapter, load_models
from arl.models.base import (
    InfraError,
    ModelTurn,
    ToolCall,
    assistant_message,
    system_message,
    tool_message,
    user_message,
)
from arl.models.llama_adapter import (
    DEFAULT_BASE_URL,
    MODEL_ID,
    TEMPLATE_DATE,
    LlamaAdapter,
    one_call_per_message,
)
from arl.models.qwen_adapter import QwenAdapter

RESPONSES = Path(__file__).parent / "fixtures" / "llama_responses"
MESSAGES = [
    system_message("You answer questions about a retail dataset."),
    user_message("What was the total revenue of invoice 559790?"),
]
TOOLS = tool_specs("v2")
REQUEST = httpx2.Request("POST", "http://localhost:8001/v1/chat/completions")


def recorded(name: str | Path) -> ChatCompletion:
    return ChatCompletion.model_validate(json.loads((RESPONSES / name).read_text()))


class FakeClient:
    """Stands in for openai.OpenAI: returns one prepared reply, or raises an error."""

    def __init__(self, reply):
        self.reply = reply
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def adapter_for(reply, **kwargs) -> tuple[LlamaAdapter, FakeClient]:
    client = FakeClient(reply)
    return LlamaAdapter(client=client, **kwargs), client


def turn_with(*calls: tuple[str, str, dict], text: str = "") -> ModelTurn:
    return ModelTurn(text, [ToolCall(call_id, name, args) for call_id, name, args in calls])


# --- set-up -------------------------------------------------------------------------------


def test_defaults_name_the_model_and_have_no_dollar_cost():
    adapter, _ = adapter_for(recorded("tool_call.json"))
    assert (adapter.name, adapter.model_id) == ("llama3.2-3b", MODEL_ID)
    assert adapter.cost(adapter.complete(MESSAGES, TOOLS)) is None


def test_builds_a_real_client_on_the_llama_port_without_sdk_retries():
    adapter = LlamaAdapter(api_key="EMPTY", timeout_s=30)
    assert isinstance(adapter.client, openai.OpenAI)
    assert str(adapter.client.base_url).rstrip("/") == DEFAULT_BASE_URL
    assert (adapter.client.max_retries, adapter.client.timeout) == (0, 30)


def test_the_catalog_entry_builds_a_llama_adapter_from_the_environment():
    env = {"LLAMA_BASE_URL": "http://gpu-node:8001/v1", "LLAMA_API_KEY": "EMPTY"}
    adapter = build_adapter("llama3.2-3b", load_models()["llama3.2-3b"], env)
    assert isinstance(adapter, LlamaAdapter)
    assert (adapter.name, adapter.model_id, adapter.usd_per_mtok) == ("llama3.2-3b", MODEL_ID, None)
    assert str(adapter.client.base_url).rstrip("/") == "http://gpu-node:8001/v1"
    assert adapter.client.timeout == 120


# --- the request --------------------------------------------------------------------------


def test_request_matches_qwens_except_the_template_settings():
    # Both models must be asked the same way, or the comparison is not fair.
    llama, llama_client = adapter_for(recorded("tool_call.json"))
    qwen_client = FakeClient(recorded("tool_call.json"))
    QwenAdapter(client=qwen_client).complete(MESSAGES, TOOLS)
    llama.complete(MESSAGES, TOOLS)
    [llama_request], [qwen_request] = llama_client.requests, qwen_client.requests
    differs = {"model", "extra_body"}
    assert {k: v for k, v in llama_request.items() if k not in differs} == {
        k: v for k, v in qwen_request.items() if k not in differs
    }
    assert llama_request["model"] == MODEL_ID
    assert (llama_request["temperature"], llama_request["seed"]) == (0, 0)


def test_fixes_the_date_the_template_writes_into_the_prompt():
    adapter, client = adapter_for(recorded("final_answer.json"))
    adapter.complete(MESSAGES, TOOLS)
    assert client.requests[0]["extra_body"] == {
        "chat_template_kwargs": {"date_string": TEMPLATE_DATE}
    }
    other, client = adapter_for(recorded("final_answer.json"), date_string="1 Dec 2011")
    other.complete(MESSAGES, TOOLS)
    assert client.requests[0]["extra_body"]["chat_template_kwargs"]["date_string"] == "1 Dec 2011"


def test_sends_a_two_call_turn_back_as_single_call_steps():
    turn = turn_with(("a", "get_invoice", {"invoice_number": "1"}), ("b", "get_top_products", {}))
    conversation = [
        *MESSAGES,
        assistant_message(turn),
        tool_message("a", {"total": 1}),
        tool_message("b", {"error": "x"}),
    ]
    adapter, client = adapter_for(recorded("final_answer.json"))
    adapter.complete(conversation, TOOLS)
    sent = client.requests[0]["messages"]
    assert [(m["role"], len(m.get("tool_calls", []))) for m in sent] == [
        ("system", 0),
        ("user", 0),
        ("assistant", 1),
        ("tool", 0),
        ("assistant", 1),
        ("tool", 0),
    ]
    assert [m.get("tool_call_id") for m in sent if m["role"] == "tool"] == ["a", "b"]


# --- one_call_per_message -----------------------------------------------------------------


def test_leaves_a_conversation_without_multi_call_turns_alone():
    single = assistant_message(turn_with(("a", "get_invoice", {"invoice_number": "1"})))
    conversation = [*MESSAGES, single, tool_message("a", {}), {"role": "assistant", "content": "x"}]
    out = one_call_per_message(conversation)
    assert out == conversation
    assert all(a is b for a, b in zip(out, conversation, strict=True))


def test_splits_calls_and_pairs_each_with_its_result():
    turn = turn_with(
        ("a", "get_invoice", {"invoice_number": "1"}),
        ("b", "get_customer_orders", {"customer_number": "2"}),
        text="Looking both up.",
    )
    conversation = [*MESSAGES, assistant_message(turn), tool_message("b", 2), tool_message("a", 1)]
    before = copy.deepcopy(conversation)
    out = one_call_per_message(conversation)
    assert conversation == before  # the runner's copy is not changed
    calls = [m for m in out if m["role"] == "assistant"]
    assert [m["tool_calls"][0]["id"] for m in calls] == ["a", "b"]
    assert [m["content"] for m in calls] == ["Looking both up.", None]
    assert [m["role"] for m in out[2:]] == ["assistant", "tool", "assistant", "tool"]
    assert [m["tool_call_id"] for m in out if m["role"] == "tool"] == ["a", "b"]


def test_keeps_results_that_answer_no_call_and_calls_with_no_result():
    turn = turn_with(("a", "get_invoice", {}), ("b", "get_invoice", {}))
    stray, duplicate = tool_message("zzz", "stray"), tool_message("a", "again")
    conversation = [assistant_message(turn), tool_message("a", 1), stray, duplicate]
    out = one_call_per_message(conversation)
    assert [(m["role"], m.get("tool_call_id")) for m in out] == [
        ("assistant", None),
        ("tool", "a"),
        ("assistant", None),  # b got no result
        ("tool", "zzz"),
        ("tool", "a"),
    ]
    assert out[3] is stray and out[4] is duplicate


def test_continues_after_a_split_turn():
    turn = turn_with(("a", "get_invoice", {}), ("b", "get_invoice", {}))
    tail = [user_message("and now?"), {"role": "assistant", "content": "ANSWER: 1"}]
    conversation = [assistant_message(turn), tool_message("a", 1), tool_message("b", 2), *tail]
    out = one_call_per_message(conversation)
    assert out[-2:] == tail
    assert len(out) == 6


def test_drops_an_empty_tool_call_list():
    message = {"role": "assistant", "content": "ANSWER: 1", "tool_calls": []}
    assert one_call_per_message([message]) == [{"role": "assistant", "content": "ANSWER: 1"}]


# --- parsing (the same code as Qwen's) ----------------------------------------------------


def test_parses_a_tool_call():
    turn = adapter_for(recorded("tool_call.json"))[0].complete(MESSAGES, TOOLS)
    [call] = turn.tool_calls
    assert (call.id, call.name, call.arguments) == (
        "chatcmpl-tool-3b1",
        "get_invoice",
        {"invoice_number": "559790"},
    )
    assert (turn.text, turn.input_tokens, turn.output_tokens) == ("", 905, 21)


def test_parses_two_tool_calls_in_one_turn():
    turn = adapter_for(recorded("two_tool_calls.json"))[0].complete(MESSAGES, TOOLS)
    assert [c.name for c in turn.tool_calls] == ["get_invoice", "get_customer_orders"]


def test_keeps_a_stale_name_for_the_registry_to_reject():
    turn = adapter_for(recorded("stale_name_call.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls[0].arguments == {"invoice_no": "559790"}


def test_parses_a_final_answer():
    turn = adapter_for(recorded("final_answer.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls == []
    assert turn.text.endswith("ANSWER: 326.40")


def test_keeps_an_unparsed_tool_call_as_text():
    turn = adapter_for(recorded("unparsed_tool_call.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls == []
    assert turn.text.startswith("<|python_tag|>get_invoice(")


def test_keeps_the_last_raw_response():
    reply = recorded("tool_call.json")
    adapter, _ = adapter_for(reply)
    adapter.complete(MESSAGES, TOOLS)
    assert adapter.last_response is reply


@pytest.mark.parametrize("path", sorted(RESPONSES.glob("live_*.json")), ids=lambda p: p.name)
def test_parses_every_recorded_live_reply(path):
    turn = adapter_for(recorded(path.name))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls or turn.text
    assert all(call.parse_error is None for call in turn.tool_calls)


# --- errors -------------------------------------------------------------------------------


def status_error(cls, status: int):
    response = httpx2.Response(status, request=REQUEST, json={"error": {"message": "x"}})
    return cls(f"Error code: {status}", response=response, body=None)


@pytest.mark.parametrize(
    "error",
    [
        openai.APITimeoutError(request=REQUEST),
        openai.APIConnectionError(request=REQUEST),
        status_error(openai.InternalServerError, 503),
        status_error(openai.RateLimitError, 429),
    ],
    ids=["timeout", "connection", "503", "429"],
)
def test_server_failures_become_infra_errors(error):
    adapter, _ = adapter_for(error)
    with pytest.raises(InfraError, match=type(error).__name__):
        adapter.complete(MESSAGES, TOOLS)


def test_a_bad_request_is_a_bug_not_an_infra_error():
    adapter, _ = adapter_for(status_error(openai.BadRequestError, 400))
    with pytest.raises(openai.BadRequestError):
        adapter.complete(MESSAGES, TOOLS)
