"""The model interface: every provider sits behind one ModelAdapter.

Day-1 contract (Person B -> Person A). Change it only in a pull request both owners approve.

Messages use the OpenAI Chat Completions shape. Every OpenAI-compatible server accepts it
(vLLM included), so a trace saves the conversation exactly as it was sent:

    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str | None,
     "tool_calls": [{"id": str, "type": "function",
                     "function": {"name": str, "arguments": <JSON string>}}]}
    {"role": "tool", "tool_call_id": str, "content": <JSON string>}

An adapter for a different API, such as the OpenAI Responses API, converts these messages
inside its own complete().
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]


class InfraError(Exception):
    """The model server failed: a timeout, a dropped connection, a rate limit or a 5xx.

    This is not the model's fault. Adapters raise it, the runner ends the trial with it, and
    the controller re-runs the trial. A trial that still fails is labelled INFRA and left out
    of the scores.
    """


@dataclass(frozen=True)
class ToolCall:
    """One tool call the model asked for.

    `arguments` is the parsed JSON object. If the model sent arguments that are not a JSON
    object, `arguments` is empty and `parse_error` says what was wrong, so the registry can
    reject the call instead of the adapter crashing.
    """

    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """A tool as the model sees it: its name, what it does and a JSON Schema for its arguments."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_chat_tool(self, strict: bool = False) -> dict[str, Any]:
        """The Chat Completions tool format, used by vLLM and other OpenAI-compatible servers."""
        function: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
        if strict:
            function["strict"] = True
        return {"type": "function", "function": function}

    def to_responses_tool(self, strict: bool = False) -> dict[str, Any]:
        """The OpenAI Responses API tool format."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": strict,
        }


@dataclass(frozen=True)
class ModelTurn:
    """One model reply: its text, the tool calls it asked for, token counts and latency."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class ModelAdapter(ABC):
    """One interface for every model provider. The runner calls only complete() and cost().

    A subclass sets up its client in __init__ and implements complete(), which must:

    - send `messages` and the `tools` to the model at temperature 0,
    - return a ModelTurn, building each ToolCall with parse_tool_call(),
    - raise InfraError for timeouts, connection errors, rate limits and 5xx responses.

    Args:
        name: The name used in configs and results, such as "qwen3.5-4b".
        model_id: The provider's model id, such as "Qwen/Qwen3.5-4B".
        usd_per_mtok: (input, output) price in US dollars per million tokens, or None for a
            self-hosted model, whose cost is then reported as None rather than 0.
    """

    def __init__(
        self, name: str, model_id: str, usd_per_mtok: tuple[float, float] | None = None
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.usd_per_mtok = usd_per_mtok

    @abstractmethod
    def complete(self, messages: list[Message], tools: Sequence[ToolSpec]) -> ModelTurn:
        """Send the conversation and the tool list to the model and return its reply."""

    def cost(self, turn: ModelTurn) -> float | None:
        """Dollar cost of one turn, or None when the model has no per-token price."""
        if self.usd_per_mtok is None:
            return None
        usd_in, usd_out = self.usd_per_mtok
        return (turn.input_tokens * usd_in + turn.output_tokens * usd_out) / 1_000_000

    @staticmethod
    def parse_tool_call(call_id: str, name: str, raw_arguments: str | dict | None) -> ToolCall:
        """Build a ToolCall from the arguments as the provider returned them.

        Providers send arguments as a JSON string. A dict is taken as already parsed. Anything
        that is not a JSON object gives empty arguments and a parse_error.
        """
        if isinstance(raw_arguments, dict):
            return ToolCall(call_id, name, raw_arguments)
        text = (raw_arguments or "").strip() or "{}"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as err:
            return ToolCall(call_id, name, {}, f"arguments are not valid JSON ({err.msg}): {text}")
        if not isinstance(parsed, dict):
            return ToolCall(call_id, name, {}, f"arguments must be a JSON object, got: {text}")
        return ToolCall(call_id, name, parsed)


def to_json(value: Any) -> str:
    """Serialize a tool result for the model. NumPy and pandas scalars become plain numbers."""
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):  # numpy and pandas scalars
        return value.item()
    if hasattr(value, "isoformat"):  # datetime, date, pandas Timestamp
        return value.isoformat()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def system_message(text: str) -> Message:
    return {"role": "system", "content": text}


def user_message(text: str) -> Message:
    return {"role": "user", "content": text}


def assistant_message(turn: ModelTurn) -> Message:
    """The model's reply as it goes back into the conversation.

    Arguments are re-serialized from the parsed dict, so a call whose arguments were not valid
    JSON is echoed as "{}": servers reject an assistant message that holds broken JSON.
    """
    message: Message = {"role": "assistant", "content": turn.text}
    if turn.tool_calls:
        message["content"] = turn.text or None  # content may be null only next to tool calls
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in turn.tool_calls
        ]
    return message


def tool_message(call_id: str, content: Any) -> Message:
    """A tool result, or a structured tool error, answering the call with id `call_id`."""
    return {"role": "tool", "tool_call_id": call_id, "content": to_json(content)}
