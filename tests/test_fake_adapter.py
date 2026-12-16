"""Tests for arl.models.fake.FakeAdapter."""

from __future__ import annotations

import pytest

from arl.models.base import ToolSpec
from arl.models.fake import FakeAdapter, call, say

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


def test_running_out_of_script_is_an_error():
    bot = FakeAdapter([say("only one")])
    bot.complete(MESSAGES, TOOLS)
    with pytest.raises(RuntimeError, match="ran out after 1 turns"):
        bot.complete(MESSAGES, TOOLS)


def test_records_what_it_was_sent():
    bot = FakeAdapter([say("a")])
    messages = list(MESSAGES)
    bot.complete(messages, TOOLS)
    messages.append({"role": "assistant", "content": "later change"})
    sent_messages, sent_tools = bot.requests[0]
    assert sent_messages == MESSAGES  # a copy, not the live list
    assert sent_tools == TOOLS
