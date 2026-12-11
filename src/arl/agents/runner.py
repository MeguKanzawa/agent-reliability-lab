"""AgentRunner: one task, as a bounded loop of model turns and tool calls.

Each step sends the conversation and the shown tool schemas to the model:

- No tool call in the reply: that text is the final answer, and the run stops.
- Tool calls: each one is validated and run by the registry, and its result goes back to
  the model. If any call in the turn is invalid and the retry budget is used up, the run
  stops (STRESS and BASELINE have budget 0). Otherwise one retry is spent: the model gets a
  structured error for each invalid call, plus the results of the valid ones, and the loop
  goes on (RECOVERY has budget 1).
- A server failure (InfraError) stops the run, to be re-run by the controller.
- After max_steps model calls without an answer, the run stops.

The budget counts turns, not calls: a turn with two invalid calls costs one retry, because
the model has not seen any feedback yet. The runner knows nothing about conditions; the
controller passes it the retry budget and system prompt from the PerturbationEngine.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from arl.agents.registry import ToolRegistry, ToolValidationError
from arl.agents.trace import Trace
from arl.models.base import (
    InfraError,
    Message,
    ModelAdapter,
    ToolCall,
    assistant_message,
    system_message,
    tool_message,
    user_message,
)
from arl.storage.schema import StopReason

logger = logging.getLogger(__name__)


class AgentRunner:
    """Runs one agent episode. Composes a ModelAdapter and a ToolRegistry."""

    def __init__(
        self,
        adapter: ModelAdapter,
        registry: ToolRegistry,
        max_steps: int = 6,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.adapter = adapter
        self.registry = registry
        self.max_steps = max_steps
        self.clock = clock

    def run(self, prompt: str, *, system_prompt: str, retry_budget: int = 0) -> Trace:
        """Run the task `prompt` and return its trace."""
        trace = Trace(messages=[system_message(system_prompt), user_message(prompt)])
        retries_left = retry_budget
        start = self.clock()
        try:
            for step in range(self.max_steps):
                try:
                    turn = self.adapter.complete(trace.messages, self.registry.specs)
                except InfraError as err:
                    logger.warning("Infra error at step %d: %s", step, err)
                    return trace.stop(StopReason.INFRA_ERROR, infra_error=str(err))
                trace.add_turn(turn, self.adapter.cost(turn))
                trace.messages.append(assistant_message(turn))
                if not turn.tool_calls:
                    return trace.stop(StopReason.ANSWERED, answer=turn.text)

                replies, any_invalid = self._run_calls(step, turn.tool_calls, trace)
                if any_invalid:
                    if retries_left == 0:
                        return trace.stop(StopReason.INVALID_CALL)
                    retries_left -= 1
                    trace.retries_used += 1
                trace.messages.extend(replies)
            return trace.stop(StopReason.MAX_STEPS)
        finally:
            trace.latency_s = self.clock() - start

    def _run_calls(
        self, step: int, calls: list[ToolCall], trace: Trace
    ) -> tuple[list[Message], bool]:
        """Run every call of one turn. Returns the tool messages and whether any was invalid."""
        replies: list[Message] = []
        any_invalid = False
        for call in calls:
            try:
                result = self.registry.execute(call)
            except ToolValidationError as err:
                trace.add_call(step, call, err)
                replies.append(tool_message(call.id, err.feedback()))
                any_invalid = True
            else:
                trace.add_call(step, call)
                replies.append(tool_message(call.id, result))
        return replies, any_invalid
