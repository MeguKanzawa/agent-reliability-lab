"""Tests for arl.models.qwen_adapter, on response files in vLLM's Chat Completions format.

Most of tests/fixtures/qwen_responses/ is hand-written in the shape vLLM returns. The live_*.json
files are real replies that `scripts/smoke_test.py --record <file>` saved from the GPU server:
live_tool_call.json is from vLLM 0.35.0 serving Qwen on the Kaggle T4 of the full run.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion

from arl.agents.tools import tool_specs
from arl.data.loader import PROJECT_ROOT
from arl.models.base import InfraError
from arl.models.qwen_adapter import QwenAdapter

RESPONSES = Path(__file__).parent / "fixtures" / "qwen_responses"
MESSAGES = [{"role": "user", "content": "What was the total revenue of invoice 559790?"}]
TOOLS = tool_specs("v2")
REQUEST = httpx2.Request("POST", "http://localhost:8000/v1/chat/completions")


def recorded(name: str) -> ChatCompletion:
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


def adapter_for(reply, **kwargs) -> tuple[QwenAdapter, FakeClient]:
    client = FakeClient(reply)
    return QwenAdapter(client=client, **kwargs), client


# --- parsing ------------------------------------------------------------------------------


def test_parses_a_tool_call():
    adapter, _ = adapter_for(recorded("tool_call.json"))
    turn = adapter.complete(MESSAGES, TOOLS)
    [call] = turn.tool_calls
    assert (call.id, call.name, call.arguments) == (
        "chatcmpl-tool-1a",
        "get_invoice",
        {"invoice_number": "559790"},
    )
    assert call.parse_error is None
    assert turn.text == ""
    assert (turn.input_tokens, turn.output_tokens) == (812, 24)
    assert turn.latency_s >= 0


def test_parses_parallel_tool_calls():
    turn = adapter_for(recorded("parallel_tool_calls.json"))[0].complete(MESSAGES, TOOLS)
    assert [c.name for c in turn.tool_calls] == ["get_invoice", "get_customer_orders"]
    assert turn.tool_calls[1].arguments == {"customer_number": "13220"}


def test_keeps_a_stale_name_for_the_registry_to_reject():
    turn = adapter_for(recorded("stale_name_call.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls[0].arguments == {"invoice_no": "559790"}


def test_parses_a_final_answer():
    turn = adapter_for(recorded("final_answer.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls == []
    assert turn.text.endswith("ANSWER: 326.40")


def test_broken_arguments_become_a_parse_error_not_a_crash():
    turn = adapter_for(recorded("broken_arguments.json"))[0].complete(MESSAGES, TOOLS)
    [call] = turn.tool_calls
    assert call.arguments == {}
    assert "not valid JSON" in call.parse_error


def test_strips_qwen_thinking_from_the_answer():
    turn = adapter_for(recorded("thinking_answer.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.text == "ANSWER: 326.40"


def test_strips_an_unclosed_thinking_block():
    adapter, _ = adapter_for(None)
    response = recorded("thinking_answer.json")
    response.choices[0].message.content = "<think>\nstill thinking when cut off"
    assert adapter.parse_response(response).text == ""


def test_keeps_an_unparsed_tool_call_as_text():
    turn = adapter_for(recorded("unparsed_tool_call.json"))[0].complete(MESSAGES, TOOLS)
    assert turn.tool_calls == []
    assert turn.text.startswith("<tool_call>")


def test_missing_usage_counts_zero_tokens():
    adapter, _ = adapter_for(None)
    response = recorded("final_answer.json")
    response.usage = None
    turn = adapter.parse_response(response)
    assert (turn.input_tokens, turn.output_tokens) == (0, 0)


def test_non_function_tool_call_becomes_an_unknown_tool():
    adapter, _ = adapter_for(None)
    response = recorded("tool_call.json")
    response.choices[0].message.tool_calls = [SimpleNamespace(id="x", type="custom")]
    [call] = adapter.parse_response(response).tool_calls
    assert call.name == "<custom tool call>"


def test_no_choices_is_an_infra_error():
    adapter, _ = adapter_for(None)
    response = recorded("final_answer.json")
    response.choices = []
    with pytest.raises(InfraError, match="no choices"):
        adapter.parse_response(response)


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


def test_parses_the_real_reply_with_the_new_parameter_name():
    turn = adapter_for(recorded("live_tool_call.json"))[0].complete(MESSAGES, TOOLS)
    assert [(call.name, call.arguments) for call in turn.tool_calls] == [
        ("get_invoice", {"invoice_number": "559790"})
    ]
    assert (turn.text, turn.input_tokens, turn.output_tokens) == ("", 982, 32)


# --- the request --------------------------------------------------------------------------


def test_sends_the_conversation_and_chat_format_tools_at_temperature_zero():
    adapter, client = adapter_for(recorded("tool_call.json"), model_id="Qwen/Qwen3.5-4B")
    adapter.complete(MESSAGES, TOOLS)
    [request] = client.requests
    assert request["model"] == "Qwen/Qwen3.5-4B"
    assert request["messages"] == MESSAGES
    assert request["tools"] == [tool.to_chat_tool() for tool in TOOLS]
    assert request["tool_choice"] == "auto"
    assert (request["temperature"], request["seed"], request["max_tokens"]) == (0, 0, 1024)
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_thinking_can_be_switched_on():
    adapter, client = adapter_for(recorded("final_answer.json"), enable_thinking=True)
    adapter.complete(MESSAGES, TOOLS)
    assert client.requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_has_no_dollar_cost():
    adapter, _ = adapter_for(recorded("tool_call.json"))
    assert adapter.cost(adapter.complete(MESSAGES, TOOLS)) is None
    assert (adapter.name, adapter.model_id) == ("qwen3.5-4b", "Qwen/Qwen3.5-4B")


def test_builds_a_real_client_without_sdk_retries():
    adapter = QwenAdapter(base_url="http://gpu-node:8000/v1", api_key="EMPTY", timeout_s=30)
    assert isinstance(adapter.client, openai.OpenAI)
    assert str(adapter.client.base_url).rstrip("/") == "http://gpu-node:8000/v1"
    assert adapter.client.max_retries == 0
    assert adapter.client.timeout == 30


# --- infra errors -------------------------------------------------------------------------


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


def test_a_bad_request_is_not_hidden_as_infra():
    adapter, _ = adapter_for(status_error(openai.BadRequestError, 400))
    with pytest.raises(openai.BadRequestError):
        adapter.complete(MESSAGES, TOOLS)


def test_an_unreachable_server_is_an_infra_error():
    adapter = QwenAdapter(base_url="http://127.0.0.1:9/v1", timeout_s=2)  # nothing listens
    with pytest.raises(InfraError, match="APIConnectionError"):
        adapter.complete(MESSAGES, TOOLS)


def test_the_model_catalog_builds_this_adapter():
    from arl.experiments.config import build_adapter, load_models

    env = {"QWEN_BASE_URL": "http://gpu-node:8000/v1", "QWEN_API_KEY": "EMPTY"}
    adapter = build_adapter("qwen3.5-4b", load_models()["qwen3.5-4b"], env)
    assert isinstance(adapter, QwenAdapter)
    assert (adapter.name, adapter.model_id, adapter.usd_per_mtok) == (
        "qwen3.5-4b",
        "Qwen/Qwen3.5-4B",
        None,
    )
    assert adapter.enable_thinking is False
    assert adapter.client.timeout == 120


# --- scripts/smoke_test.py ----------------------------------------------------------------


def load_smoke_test(monkeypatch, reply):
    spec = importlib.util.spec_from_file_location(
        "smoke_test", PROJECT_ROOT / "scripts" / "smoke_test.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter, client = adapter_for(reply)
    monkeypatch.setattr(module, "build_adapter", lambda name, settings: adapter)
    monkeypatch.setattr(module, "load_dotenv", lambda: None)
    return module, client


def test_smoke_test_prints_the_call_and_records_the_reply(monkeypatch, tmp_path, capsys):
    smoke, client = load_smoke_test(monkeypatch, recorded("tool_call.json"))
    saved = tmp_path / "live_tool_call.json"
    assert smoke.main(["--model", "qwen3.5-4b", "--record", str(saved)]) == 0
    assert 'tool call: get_invoice({"invoice_number": "559790"})' in capsys.readouterr().out
    shown = {t["function"]["name"]: t for t in client.requests[0]["tools"]}
    assert "invoice_number" in shown["get_invoice"]["function"]["parameters"]["properties"]
    assert ChatCompletion.model_validate(json.loads(saved.read_text())) == recorded(
        "tool_call.json"
    )


def test_smoke_test_fails_when_no_tool_call_comes_back(monkeypatch, capsys):
    smoke, _ = load_smoke_test(monkeypatch, recorded("final_answer.json"))
    assert smoke.main(["--model", "qwen3.5-4b"]) == 2
    assert "tool-call parser" in capsys.readouterr().out


def test_smoke_test_explains_an_unreachable_server(monkeypatch, capsys):
    smoke, _ = load_smoke_test(monkeypatch, openai.APIConnectionError(request=REQUEST))
    assert smoke.main(["--model", "qwen3.5-4b"]) == 1
    assert "Could not reach qwen3.5-4b" in capsys.readouterr().out


def test_smoke_test_rejects_a_model_not_in_the_catalog(monkeypatch, capsys):
    smoke, _ = load_smoke_test(monkeypatch, recorded("tool_call.json"))
    assert smoke.main(["--model", "llama-9"]) == 1
    assert "is not in" in capsys.readouterr().out
