"""Tests for arl.models.fake.FakeAdapter."""

from __future__ import annotations

import pytest

from arl.models.base import InfraError, ModelAdapter, ModelTurn, ToolCall, ToolSpec
from arl.models.fake import FakeAdapter, call, call_many, call_raw, say

MESSAGES = [{"role": "user", "content": "What was the total of invoice 559790?"}]
TOOLS = [ToolSpec("get_invoice", "Look up one invoice.", {"type": "object", "properties": {}})]


def test_replays_turns_in_order():
    bot = FakeAdapter([call("get_invoice", invoice_no="559790"), say("ANSWER: 326.40")])
    first = bot.complete(MESSAGES, TOOLS)
    second = bot.complete(MESSAGES, TOOLS)
    assert first.tool_calls[0].name == "get_invoice"
    assert first.tool_calls[0].arguments == {"invoice_no": "559790"}
    assert second.text == "ANSWER: 326.40"
    assert second.tool_calls == []
    assert bot.remaining == 0


def test_replays_a_stale_name_call_as_written():
    bot = FakeAdapter([call("get_invoice", invoice_no="559790")])  # stale v1 name under v2
    assert bot.complete(MESSAGES, TOOLS).tool_calls[0].arguments == {"invoice_no": "559790"}


def test_raises_scripted_exceptions():
    bot = FakeAdapter([InfraError("504 gateway timeout"), say("ok")])
    with pytest.raises(InfraError, match="504"):
        bot.complete(MESSAGES, TOOLS)
    assert bot.complete(MESSAGES, TOOLS).text == "ok"


def test_running_out_of_script_is_an_error():
    bot = FakeAdapter([say("only one")])
    bot.complete(MESSAGES, TOOLS)
    with pytest.raises(RuntimeError, match="ran out after 1 turns"):
        bot.complete(MESSAGES, TOOLS)


def test_assigns_unique_call_ids():
    bot = FakeAdapter(
        [
            call_many(("get_invoice", {"invoice_no": "1"}), ("get_invoice", {"invoice_no": "2"})),
            call("get_invoice", invoice_no="3"),
        ]
    )
    ids = [c.id for c in bot.complete(MESSAGES, TOOLS).tool_calls]
    ids += [c.id for c in bot.complete(MESSAGES, TOOLS).tool_calls]
    assert ids == ["call_0_0", "call_0_1", "call_1_0"]


def test_keeps_given_ids_and_token_counts():
    turn = ModelTurn("", [ToolCall("abc", "get_invoice", {})], input_tokens=7, output_tokens=3)
    out = FakeAdapter([turn]).complete(MESSAGES, TOOLS)
    assert out.tool_calls[0].id == "abc"
    assert (out.input_tokens, out.output_tokens) == (7, 3)


def test_estimates_token_counts_when_missing():
    out = FakeAdapter([say("ANSWER: 326.40")]).complete(MESSAGES, TOOLS)
    assert out.input_tokens > 0
    assert out.output_tokens > 0


def test_records_what_it_was_sent():
    bot = FakeAdapter([say("a")])
    messages = list(MESSAGES)
    bot.complete(messages, TOOLS)
    messages.append({"role": "assistant", "content": "later change"})
    sent_messages, sent_tools = bot.requests[0]
    assert sent_messages == MESSAGES  # a copy, not the live list
    assert sent_tools == TOOLS


def test_call_raw_keeps_the_parse_error():
    out = FakeAdapter([call_raw("get_invoice", '{"invoice_no": ')]).complete(MESSAGES, TOOLS)
    assert out.tool_calls[0].parse_error is not None


def test_cost_follows_the_price():
    bot = FakeAdapter([say("x")], usd_per_mtok=(1.0, 2.0))
    turn = bot.complete(MESSAGES, TOOLS)
    assert bot.cost(turn) == pytest.approx((turn.input_tokens + 2 * turn.output_tokens) / 1e6)
    assert isinstance(bot, ModelAdapter)
