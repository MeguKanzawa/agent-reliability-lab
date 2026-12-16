"""Trace: what happened in one agent run, recorded while it happens.

The runner fills a Trace. The controller adds the trial details (ids, condition, seed, code
version) and saves it as a TraceRecord (arl.storage.schema). A Trace holds no score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from arl.agents.registry import ToolValidationError
from arl.models.base import Message, ModelTurn, ToolCall
from arl.storage.schema import StopReason, ToolCallRecord


@dataclass
class Trace:
    """What happened in one agent run: messages, tool calls, counts and why it stopped."""

    messages: list[Message] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    retries_used: int = 0
    final_answer: str | None = None
    stop_reason: StopReason | None = None
    infra_error: str | None = None
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # stays None for a model with no token price
    latency_s: float = 0.0

    def add_turn(self, turn: ModelTurn, cost: float | None) -> None:
        """Count one model call, its tokens and its cost."""
        self.model_calls += 1
        self.input_tokens += turn.input_tokens
        self.output_tokens += turn.output_tokens
        if cost is not None:
            self.cost_usd = (self.cost_usd or 0.0) + cost

    def add_call(self, step: int, call: ToolCall, error: ToolValidationError | None = None) -> None:
        """Record one tool call, and why it was rejected if it was."""
        self.tool_calls.append(
            ToolCallRecord(
                step=step,
                id=call.id,
                name=call.name,
                arguments=call.arguments,
                valid=error is None,
                error=str(error) if error else None,
                error_kind=error.kind if error else None,
            )
        )

    def stop(
        self, reason: StopReason, answer: str | None = None, infra_error: str | None = None
    ) -> Trace:
        """End the run and return the trace."""
        self.stop_reason = reason
        self.final_answer = answer
        self.infra_error = infra_error
        return self
