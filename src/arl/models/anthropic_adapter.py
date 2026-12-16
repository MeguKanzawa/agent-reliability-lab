"""AnthropicAdapter: Fable 5.2 (claude-fable-5-2) through the Anthropic Messages API.

Fable 5.2 is the reference model next to the two small open models: a hosted frontier model,
so it needs no GPU, but it has a token price, and cost() returns dollars (usd_per_mtok in
configs/models.toml). The SDK signs in with ANTHROPIC_API_KEY from .env, or with an
`ant auth login` sign-in when no key is set.

The runner's messages use the Chat Completions shape (see arl.models.base). complete() turns
them into the Messages API shape: system messages become the `system` parameter, tool calls
become `tool_use` blocks, and each run of tool messages becomes one user message of
`tool_result` blocks, as the API wants for parallel calls.

How the request differs from Qwen and Llama (temperature 0, seed 0, 1024 tokens):

- The model always thinks, and it accepts no temperature or seed (both return a 400), so its
  replies are not deterministic: the saved traces are the record. `effort` sets how much it
  thinks; "low" is the nearest it gets to Qwen with thinking off and to Llama, which has none.
- Thinking counts toward max_tokens and is billed as output, so the limit is higher and
  output_tokens includes it.
- Tools go out without `strict`, so the model may send any arguments, and the registry, not
  the API, rejects a stale parameter name, as for the open models. tool_choice is auto:
  forcing a tool call returns a 400 on this model.
- Thinking blocks must go back unchanged in the later requests of a conversation, and the API
  rejects (400) a request whose earlier turns changed. The trace's Chat Completions shape has
  no place for them, so the adapter keeps each reply's content blocks, keyed by its tool call
  ids, and sends them back in place of the converted assistant message.
- The SDK itself retries timeouts, connection errors, 429 and 5xx (529 "overloaded"
  included), waiting as the server asks, because a re-run trial would pay for its earlier
  calls again. Only an error that remains becomes an InfraError; the latency of a retried
  call includes the waits.
- A refusal (stop_reason "refusal") is the model's own answer, not an infra error. No
  fallback model is set, so another model never answers in its place; the turn's text says
  it refused, and the trace shows that.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

import anthropic

from arl.models.base import InfraError, Message, ModelAdapter, ModelTurn, ToolSpec

MODEL_ID = "claude-fable-5-2"

INFRA_ERRORS = (
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,  # every 5xx, 529 "overloaded" included
)


class AnthropicAdapter(ModelAdapter):
    """Talks to the Anthropic Messages API.

    Args:
        name: The name used in configs and results.
        model_id: The API's model id.
        usd_per_mtok: (input, output) price in US dollars per million tokens.
        base_url: Another API URL; None for the default.
        api_key: The API key (from ANTHROPIC_API_KEY). None or "" lets the SDK find a key
            or sign-in itself.
        timeout_s: Seconds before a request counts as failed.
        client: An Anthropic client; tests pass a fake one.
        effort: How much the model thinks: low, medium, high, xhigh or max.
        max_tokens: The longest output allowed, thinking included.
        max_retries: How often the SDK retries a failed request.
    """

    def __init__(
        self,
        name: str = "fable-5.2",
        model_id: str = MODEL_ID,
        usd_per_mtok: tuple[float, float] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        client: Any = None,
        effort: str = "low",
        max_tokens: int = 16000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(name, model_id, usd_per_mtok)
        self.client = client or anthropic.Anthropic(
            api_key=api_key or None,  # empty: let the SDK find the key or sign-in
            base_url=base_url,
            timeout=timeout_s,
            max_retries=max_retries,
        )
        self.effort = effort
        self.max_tokens = max_tokens
        self.last_response: Any = None  # the raw reply, for scripts/smoke_test.py --record
        # Content blocks of this conversation's replies with tool calls, by their call ids.
        self.replies: dict[tuple[str, ...], list[Any]] = {}

    def complete(self, messages: list[Message], tools: Sequence[ToolSpec]) -> ModelTurn:
        """Send the conversation as one Messages API request and parse the reply.

        Timeouts, connection errors, rate limits and server errors raise InfraError. A reply with
        tool calls is kept, so the next request sends it back exactly as the API sent it.
        """
        if not any(message["role"] == "assistant" for message in messages):
            self.replies.clear()  # a new conversation
        system, converted = self.convert(messages)
        request: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "messages": converted,
            "tools": [messages_api_tool(tool) for tool in tools],
            "tool_choice": {"type": "auto"},
            "output_config": {"effort": self.effort},
        }
        if system:
            request["system"] = system
        start = time.perf_counter()
        try:
            response = self.client.messages.create(**request)
        except INFRA_ERRORS as err:
            raise InfraError(f"{type(err).__name__}: {err}") from err
        self.last_response = response
        turn = self.parse_response(response, latency_s=time.perf_counter() - start)
        if turn.tool_calls:
            self.replies[tuple(call.id for call in turn.tool_calls)] = response.content
        return turn

    def convert(self, messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        """The `system` text and the Messages API messages for a Chat Completions conversation."""
        system: list[str] = []
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message["role"]
            if role == "system":
                system.append(message["content"])
            elif role == "assistant":
                converted.append({"role": "assistant", "content": self._assistant(message)})
            elif role == "tool":
                result = {
                    "type": "tool_result",
                    "tool_use_id": message["tool_call_id"],
                    "content": message["content"],
                }
                last = converted[-1] if converted else None
                if last and last["role"] == "user" and isinstance(last["content"], list):
                    last["content"].append(result)  # all results of one turn in one message
                else:
                    converted.append({"role": "user", "content": [result]})
            else:
                converted.append({"role": "user", "content": message["content"]})
        return "\n\n".join(system), converted

    def _assistant(self, message: Message) -> list[Any]:
        """The content of an assistant message: the reply as the API sent it, if this adapter
        got it, else blocks rebuilt from the Chat Completions message."""
        calls = message.get("tool_calls") or []
        key = tuple(call["id"] for call in calls)
        if calls and key in self.replies:
            return self.replies[key]
        blocks: list[dict[str, Any]] = []
        if message.get("content"):
            blocks.append({"type": "text", "text": message["content"]})
        for call in calls:
            function = call["function"]
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call["id"],
                    "name": function["name"],
                    "input": json_object(function["arguments"]),
                }
            )
        return blocks

    def parse_response(self, response: Any, latency_s: float = 0.0) -> ModelTurn:
        """Turn a Messages API response into a ModelTurn."""
        usage = response.usage
        input_tokens = (
            usage.input_tokens
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0)
        )
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) or "no category"
            return ModelTurn(
                text=f"[refused: {category}]",
                input_tokens=input_tokens,
                output_tokens=usage.output_tokens,
                latency_s=latency_s,
            )
        blocks = response.content
        text = "\n".join(block.text for block in blocks if block.type == "text").strip()
        calls = [
            self.parse_tool_call(block.id, block.name, block.input)
            for block in blocks
            if block.type == "tool_use"
        ]
        return ModelTurn(
            text=text,
            tool_calls=calls,
            input_tokens=input_tokens,
            output_tokens=usage.output_tokens,
            latency_s=latency_s,
        )


def messages_api_tool(tool: ToolSpec) -> dict[str, Any]:
    """A tool in the Messages API format, without `strict`: the registry validates calls."""
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


def json_object(arguments: str | None) -> dict[str, Any]:
    """Tool call arguments from the Chat Completions JSON string; {} if not a JSON object."""
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
