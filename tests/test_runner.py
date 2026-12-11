"""Tests for arl.agents.runner.AgentRunner, driven by FakeAdapter (no API calls)."""

from __future__ import annotations

import json
from itertools import count
from pathlib import Path

import pytest

from arl.agents.registry import ToolRegistry, recorded_handlers
from arl.agents.runner import AgentRunner
from arl.experiments.perturb import PerturbationEngine
from arl.models.base import InfraError, ModelTurn, ToolCall
from arl.models.fake import FakeAdapter, call, call_many, call_raw, say
from arl.storage.schema import StopReason

RECORDED = Path(__file__).parent / "fixtures" / "tool_results_sample.json"
PROMPT = "What was the total revenue of invoice 559790?"
SYSTEM = PerturbationEngine().apply("baseline").system_prompt

STALE_CALL = call("get_invoice", invoice_no="559790")  # v1 name, rejected under v2
GOOD_CALL = call("get_invoice", invoice_number="559790")
ANSWER = say("The invoice total was 326.40.\nANSWER: 326.40")


def runner(script, version="v2", **kwargs) -> tuple[AgentRunner, FakeAdapter]:
    bot = FakeAdapter(script, **kwargs)
    registry = ToolRegistry(recorded_handlers(RECORDED), shown=version)
    return AgentRunner(bot, registry, max_steps=6), bot


def tool_contents(trace) -> list[dict]:
    return [json.loads(m["content"]) for m in trace.messages if m["role"] == "tool"]


# --- normal runs --------------------------------------------------------------------------


def test_valid_call_then_answer():
    agent, _ = runner([call("get_invoice", invoice_no="559790"), ANSWER], version="v1")
    trace = agent.run(PROMPT, system_prompt=SYSTEM)
    assert trace.stop_reason is StopReason.ANSWERED
    assert trace.final_answer.endswith("ANSWER: 326.40")
    assert [m["role"] for m in trace.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert tool_contents(trace)[0]["total_revenue"] == 326.4
    [record] = trace.tool_calls
    assert (record.step, record.name, record.valid, record.error) == (0, "get_invoice", True, None)
    assert (trace.model_calls, trace.retries_used) == (2, 0)


def test_answer_without_tools():
    agent, _ = runner([say("ANSWER: 1")])
    trace = agent.run(PROMPT, system_prompt=SYSTEM)
    assert (trace.stop_reason, trace.final_answer, trace.tool_calls) == (
        StopReason.ANSWERED,
        "ANSWER: 1",
        [],
    )


def test_model_is_shown_the_registry_schemas():
    agent, bot = runner([ANSWER], version="v2")
    agent.run(PROMPT, system_prompt=SYSTEM)
    messages, tools = bot.requests[0]
    assert messages[0] == {"role": "system", "content": SYSTEM}
    assert messages[1] == {"role": "user", "content": PROMPT}
    assert "invoice_number" in tools[0].parameters["properties"]


def test_not_found_is_a_normal_result_and_costs_no_retry():
    agent, _ = runner([call("get_invoice", invoice_number="999999"), say("ANSWER: unknown")])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=0)
    assert trace.stop_reason is StopReason.ANSWERED
    assert tool_contents(trace)[0]["error"] == "not_found"
    assert trace.retries_used == 0
    assert trace.tool_calls[0].valid


# --- invalid calls and the retry budget ---------------------------------------------------


def test_stress_stops_at_the_first_invalid_call():
    agent, bot = runner([STALE_CALL, ANSWER])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=0)
    assert trace.stop_reason is StopReason.INVALID_CALL
    assert trace.final_answer is None
    assert (trace.model_calls, trace.retries_used, bot.remaining) == (1, 0, 1)
    [record] = trace.tool_calls
    assert not record.valid
    assert record.error_kind == "invalid_arguments"
    assert "unexpected argument 'invoice_no'" in record.error
    assert trace.messages[-1]["role"] == "assistant"  # no feedback was sent


def test_retry_budget_is_one():
    agent, bot = runner([STALE_CALL] * 5)
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=1)
    assert trace.retries_used == 1
    assert trace.stop_reason is StopReason.INVALID_CALL
    assert trace.model_calls == 2
    assert bot.remaining == 3


def test_recovery_sends_structured_feedback_then_succeeds():
    agent, bot = runner([STALE_CALL, GOOD_CALL, ANSWER])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=1)
    assert trace.stop_reason is StopReason.ANSWERED
    assert trace.retries_used == 1
    assert [r.valid for r in trace.tool_calls] == [False, True]
    feedback = tool_contents(trace)[0]
    assert feedback["error"] == "invalid_arguments"
    assert list(feedback["expected_arguments"]) == ["invoice_number"]
    second_request = bot.requests[1][0]
    assert json.loads(second_request[-1]["content"]) == feedback  # the model saw the feedback


def test_two_invalid_calls_in_one_turn_cost_one_retry():
    stale_pair = call_many(
        ("get_invoice", {"invoice_no": "567855"}),
        ("get_customer_orders", {"customer_id": "13220"}),
    )
    fixed_pair = call_many(
        ("get_invoice", {"invoice_number": "567855"}),
        ("get_customer_orders", {"customer_number": "13220"}),
    )
    agent, _ = runner([stale_pair, fixed_pair, say("ANSWER: United Kingdom | 92.80")])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=1)
    assert trace.stop_reason is StopReason.ANSWERED
    assert trace.retries_used == 1
    assert [r.valid for r in trace.tool_calls] == [False, False, True, True]
    assert [r.step for r in trace.tool_calls] == [0, 0, 1, 1]


def test_a_valid_call_next_to_an_invalid_one_still_runs():
    mixed = call_many(
        ("get_invoice", {"invoice_number": "567855"}),
        ("get_customer_orders", {"customer_id": "13220"}),
    )
    agent, _ = runner([mixed, say("ANSWER: x")])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=1)
    contents = tool_contents(trace)
    assert contents[0]["invoice"] == "567855"
    assert contents[1]["error"] == "invalid_arguments"


def test_unknown_tool_uses_the_retry():
    agent, _ = runner([call("get_order_details", order_id="567855"), GOOD_CALL, ANSWER])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=1)
    assert trace.stop_reason is StopReason.ANSWERED
    assert trace.tool_calls[0].error_kind == "unknown_tool"
    assert tool_contents(trace)[0]["available_tools"][0] == "get_invoice"


def test_broken_json_gets_feedback():
    agent, _ = runner([call_raw("get_invoice", '{"invoice_number": '), GOOD_CALL, ANSWER])
    trace = agent.run(PROMPT, system_prompt=SYSTEM, retry_budget=1)
    assert trace.stop_reason is StopReason.ANSWERED
    assert "not valid JSON" in trace.tool_calls[0].error


# --- limits and failures ------------------------------------------------------------------


def test_step_limit_stops_a_looping_model():
    agent, bot = runner([GOOD_CALL] * 10)
    trace = agent.run(PROMPT, system_prompt=SYSTEM)
    assert trace.stop_reason is StopReason.MAX_STEPS
    assert trace.final_answer is None
    assert trace.model_calls == 6
    assert bot.remaining == 4


def test_infra_error_ends_the_trial():
    agent, _ = runner([InfraError("504 Gateway Timeout")])
    trace = agent.run(PROMPT, system_prompt=SYSTEM)
    assert trace.stop_reason is StopReason.INFRA_ERROR
    assert trace.infra_error == "504 Gateway Timeout"
    assert trace.model_calls == 0


def test_infra_error_after_a_tool_call_keeps_what_happened():
    agent, _ = runner([GOOD_CALL, InfraError("connection reset")])
    trace = agent.run(PROMPT, system_prompt=SYSTEM)
    assert trace.stop_reason is StopReason.INFRA_ERROR
    assert trace.model_calls == 1
    assert len(trace.tool_calls) == 1


def test_max_steps_must_be_positive():
    with pytest.raises(ValueError):
        AgentRunner(FakeAdapter([]), ToolRegistry(recorded_handlers(RECORDED)), max_steps=0)


# --- tokens, cost and latency -------------------------------------------------------------


def test_tokens_cost_and_latency_add_up():
    turns = [
        ModelTurn("", [ToolCall("a", "get_invoice", {"invoice_number": "559790"})], 1000, 20),
        ModelTurn("ANSWER: 326.40", [], 1500, 10),
    ]
    bot = FakeAdapter(turns, usd_per_mtok=(0.10, 0.50))
    ticks = count(start=10.0, step=0.5)
    agent = AgentRunner(
        bot, ToolRegistry(recorded_handlers(RECORDED), shown="v2"), clock=lambda: next(ticks)
    )
    trace = agent.run(PROMPT, system_prompt=SYSTEM)
    assert (trace.input_tokens, trace.output_tokens) == (2500, 30)
    assert trace.cost_usd == pytest.approx((2500 * 0.10 + 30 * 0.50) / 1e6)
    assert trace.latency_s == pytest.approx(0.5)


def test_cost_stays_none_without_a_price():
    agent, _ = runner([ANSWER])
    assert agent.run(PROMPT, system_prompt=SYSTEM).cost_usd is None
