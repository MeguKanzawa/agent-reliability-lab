"""FakeAdapter: replays a script of model turns. No network, no API key, no cost.

Tests use it so that every runner and controller path runs fast, free and the same every time.
scripts/make_sample_traces.py uses it to write tests/fixtures/traces_sample.jsonl.

    bot = FakeAdapter([call("get_invoice", invoice_no="559790"), say("ANSWER: 326.40")])

A script item that is an exception, such as InfraError("timeout"), is raised instead of
returned, which is how tests simulate a model server failing.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from arl.models.base import Message, ModelAdapter, ModelTurn, ToolCall, ToolSpec

ScriptItem = ModelTurn | Exception


def say(text: str) -> ModelTurn:
    """A turn where the model replies with text and calls no tool."""
    return ModelTurn(text)


def call(tool: str, /, **arguments: Any) -> ModelTurn:
    """A turn with one tool call."""
    return ModelTurn("", [ToolCall("", tool, arguments)])


def call_many(*calls: tuple[str, dict[str, Any]]) -> ModelTurn:
    """A turn with several tool calls at once, given as (tool, arguments) pairs."""
    return ModelTurn("", [ToolCall("", tool, arguments) for tool, arguments in calls])


def call_raw(tool: str, raw_arguments: str) -> ModelTurn:
    """A turn whose arguments arrive as raw text, which may be broken JSON."""
    return ModelTurn("", [ModelAdapter.parse_tool_call("", tool, raw_arguments)])


class FakeAdapter(ModelAdapter):
    """Returns the scripted turns in order and records every request it receives.

    Tool calls without an id get one ("call_<turn>_<n>"). Turns without token counts get a
    rough count (4 characters per token), so token and cost charts have data to show.
    """

    def __init__(
        self,
        script: Sequence[ScriptItem],
        name: str = "fake",
        model_id: str = "fake",
        usd_per_mtok: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(name, model_id, usd_per_mtok)
        self._script = list(script)
        self._turns_served = 0
        self.requests: list[tuple[list[Message], list[ToolSpec]]] = []

    @property
    def remaining(self) -> int:
        """How many script items are left."""
        return len(self._script)

    def complete(self, messages: list[Message], tools: Sequence[ToolSpec]) -> ModelTurn:
        """Return the next scripted turn, or raise it if it is an exception.

        Raises RuntimeError when the script has run out.
        """
        self.requests.append((copy.deepcopy(messages), list(tools)))
        if not self._script:
            raise RuntimeError(f"FakeAdapter script ran out after {self._turns_served} turns")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        turn = self._finish(item, messages)
        self._turns_served += 1
        return turn

    def _finish(self, turn: ModelTurn, messages: list[Message]) -> ModelTurn:
        calls = [
            c if c.id else replace(c, id=f"call_{self._turns_served}_{n}")
            for n, c in enumerate(turn.tool_calls)
        ]
        input_tokens = turn.input_tokens or len(json.dumps(messages)) // 4
        output_tokens = turn.output_tokens or max(
            1,
            (len(turn.text) + sum(len(json.dumps(c.arguments)) + len(c.name) for c in calls)) // 4,
        )
        return replace(
            turn, tool_calls=calls, input_tokens=input_tokens, output_tokens=output_tokens
        )
