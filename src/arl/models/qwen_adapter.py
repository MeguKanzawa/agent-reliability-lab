"""QwenAdapter: Qwen3.5-4B served by vLLM, through the OpenAI-compatible Chat Completions API.

It works with any OpenAI-compatible server (vLLM, SGLang, Ollama, LM Studio); docs/qwen_server.md
says how to start one. vLLM needs tool calling switched on, for example:

    vllm serve Qwen/Qwen3.5-4B --enable-auto-tool-choice --tool-call-parser qwen3_coder

The model is self-hosted, so it has no token price: cost() returns None, and results compare
Qwen and Llama on tokens and latency rather than dollars.

What counts as an infra error: timeouts, refused connections, 429 and 5xx responses. Other
4xx errors (a malformed request, a conversation longer than the server allows) are bugs or
config mistakes in our code, so they are raised as they are and stop the run.

If the server's tool parser cannot read a tool call, vLLM returns it as plain text; that text
is kept as the model's answer, so the trace shows what the model tried to send.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

import openai
from openai import OpenAI

from arl.models.base import InfraError, Message, ModelAdapter, ModelTurn, ToolCall, ToolSpec

INFRA_ERRORS = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)

# Qwen's reasoning, if thinking is on and the server does not strip it. An unclosed block
# (the reply was cut off) is removed up to the end.
THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)\s*", re.DOTALL)


class QwenAdapter(ModelAdapter):
    """Talks to an OpenAI-compatible server through Chat Completions.

    Args:
        name: The name used in configs and results.
        model_id: The model name the server serves.
        usd_per_mtok: None for a self-hosted model.
        base_url: The server's /v1 URL (from QWEN_BASE_URL).
        api_key: Any string for vLLM without auth (from QWEN_API_KEY).
        timeout_s: Seconds before a request counts as an infra error.
        client: An OpenAI-compatible client; tests pass a fake one.
        enable_thinking: Qwen's thinking mode. Off by default: shorter, cheaper turns.
        max_tokens: The longest reply allowed.
    """

    def __init__(
        self,
        name: str = "qwen3.5-4b",
        model_id: str = "Qwen/Qwen3.5-4B",
        usd_per_mtok: tuple[float, float] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        client: Any = None,
        enable_thinking: bool = False,
        max_tokens: int = 1024,
    ) -> None:
        super().__init__(name, model_id, usd_per_mtok)
        # max_retries=0: the controller re-runs INFRA trials itself and counts the attempts.
        self.client = client or OpenAI(
            base_url=base_url or "http://localhost:8000/v1",
            api_key=api_key or "EMPTY",
            timeout=timeout_s,
            max_retries=0,
        )
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.last_response: Any = None  # the raw reply, for scripts/smoke_test.py --record

    def complete(self, messages: list[Message], tools: Sequence[ToolSpec]) -> ModelTurn:
        """Send the conversation as one Chat Completions request and parse the reply.

        Temperature and seed are 0. Timeouts, connection errors, rate limits and server errors
        raise InfraError.
        """
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                tools=[tool.to_chat_tool() for tool in tools],
                tool_choice="auto",
                temperature=0,
                seed=0,
                max_tokens=self.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
            )
        except INFRA_ERRORS as err:
            raise InfraError(f"{type(err).__name__}: {err}") from err
        self.last_response = response
        return self.parse_response(response, latency_s=time.perf_counter() - start)

    def parse_response(self, response: Any, latency_s: float = 0.0) -> ModelTurn:
        """Turn a Chat Completions response into a ModelTurn."""
        if not response.choices:
            raise InfraError("the server returned no choices")
        message = response.choices[0].message
        calls = [self._tool_call(call) for call in message.tool_calls or []]
        text = THINK_BLOCK.sub("", message.content or "").strip()
        usage = response.usage
        return ModelTurn(
            text=text,
            tool_calls=calls,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency_s,
        )

    def _tool_call(self, call: Any) -> ToolCall:
        function = getattr(call, "function", None)
        if function is None:  # a non-function tool call; no tool of ours has that type
            return ToolCall(call.id, f"<{call.type} tool call>", {})
        return self.parse_tool_call(call.id, function.name, function.arguments)
