"""LlamaAdapter: Llama 3.2 3B Instruct served by vLLM.

The model is open-weight and self-hosted, like Qwen: scripts/serve_llama.sh starts it on a GPU
(a free Colab T4), and docs/llama_server.md walks through the setup. It has no token price, so
cost() returns None.

It extends QwenAdapter, so both models get the same request settings (temperature 0, seed 0,
the same reply limit), the same response parsing and the same infra-error rules. A reply the
server's tool-call parser could not read stays as text for both. Only two things differ, and
both come from Meta's chat template (tool_chat_template_llama3.2_json.jinja), which
serve_llama.sh passes to vLLM:

- The template writes one tool call per assistant message and raises an error on more, which
  vLLM returns as a 400. When the model called two tools in one turn, the conversation is sent
  back as two single-call steps, each followed by its result: the same calls and results, in
  the same order.
- The template writes today's date into the system prompt. A fixed `date_string` keeps the
  prompt the same on every day of a run that spans several Colab sessions.

Llama 3.2 has no thinking mode, so there is no `enable_thinking`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from arl.models.base import InfraError, Message, ModelTurn, ToolSpec
from arl.models.qwen_adapter import INFRA_ERRORS, QwenAdapter

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"  # the Hugging Face repo vLLM serves
DEFAULT_BASE_URL = "http://localhost:8001/v1"  # serve_llama.sh's port; Qwen uses 8000
# The date Meta's template falls back to when it has no clock. Pinning it keeps the system
# prompt identical on every day of the run, so the date never changes a reply.
TEMPLATE_DATE = "26 Jul 2024"


class LlamaAdapter(QwenAdapter):
    """Talks to a vLLM server running Llama 3.2 3B Instruct.

    Args:
        name: The name used in configs and results.
        model_id: The model name the server serves.
        usd_per_mtok: None for a self-hosted model.
        base_url: The server's /v1 URL (from LLAMA_BASE_URL).
        api_key: Any string for vLLM without auth (from LLAMA_API_KEY).
        timeout_s: Seconds before a request counts as an infra error.
        client: An OpenAI-compatible client; tests pass a fake one.
        max_tokens: The longest reply allowed (the same as Qwen's).
        date_string: The "Today Date" the chat template writes into the system prompt.
    """

    def __init__(
        self,
        name: str = "llama3.2-3b",
        model_id: str = MODEL_ID,
        usd_per_mtok: tuple[float, float] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        client: Any = None,
        max_tokens: int = 1024,
        date_string: str = TEMPLATE_DATE,
    ) -> None:
        # Everything except the port and the date is Qwen's setup, so both models are called
        # the same way.
        super().__init__(
            name=name,
            model_id=model_id,
            usd_per_mtok=usd_per_mtok,
            base_url=base_url or DEFAULT_BASE_URL,
            api_key=api_key,
            timeout_s=timeout_s,
            client=client,
            max_tokens=max_tokens,
        )
        self.date_string = date_string

    def complete(self, messages: list[Message], tools: Sequence[ToolSpec]) -> ModelTurn:
        """Send the conversation and tool list to the server and return the parsed turn.

        The request matches QwenAdapter.complete() except for the model name, the split of
        multi-call turns and the pinned template date. A timeout or server error raises
        InfraError; any other error (such as a 400 for a bad request) propagates, since it
        points at a bug rather than a flaky server.
        """
        start = time.perf_counter()  # latency covers the whole request, as for Qwen
        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                # Meta's template accepts one tool call per assistant message.
                messages=one_call_per_message(messages),
                tools=[tool.to_chat_tool() for tool in tools],
                # The model decides whether to call a tool or answer.
                tool_choice="auto",
                # Greedy decoding with a fixed seed: the same prompt gives the same reply.
                temperature=0,
                seed=0,
                max_tokens=self.max_tokens,
                # vLLM passes chat_template_kwargs to the template, which pins its date.
                extra_body={"chat_template_kwargs": {"date_string": self.date_string}},
            )
        except INFRA_ERRORS as err:
            raise InfraError(f"{type(err).__name__}: {err}") from err
        # Kept so scripts/smoke_test.py --record can save the raw reply as a test fixture.
        self.last_response = response
        # QwenAdapter's parser: vLLM returns the same OpenAI shape for both models.
        return self.parse_response(response, latency_s=time.perf_counter() - start)


def one_call_per_message(messages: list[Message]) -> list[Message]:
    """The conversation with every assistant message holding at most one tool call.

    An assistant message with several calls becomes one message per call, each followed by the
    tool result that answers it (matched on tool_call_id). Its text stays on the first one,
    although the template shows only the call. A result that answers none of the calls is kept
    after them, in order. An empty `tool_calls` list is dropped, since the template rejects it.
    The input is not changed.
    """
    out: list[Message] = []
    i = 0  # index into `messages`; the inner loop below can advance it past several results
    while i < len(messages):
        message = messages[i]
        calls = message.get("tool_calls")
        # System, user and tool messages, and assistant turns with no list or one call, pass
        # through unchanged.
        if message.get("role") != "assistant" or calls is None or len(calls) == 1:
            out.append(message)
            i += 1
            continue
        # An empty list: keep the message, minus the key the template rejects.
        if not calls:
            out.append({k: v for k, v in message.items() if k != "tool_calls"})
            i += 1
            continue

        # Several calls: collect the tool results that follow this turn, keyed by call id.
        i += 1
        ids = {call["id"] for call in calls}
        results: dict[str, Message] = {}
        unmatched: list[Message] = []  # results for unknown or repeated ids, kept in order
        while i < len(messages) and messages[i].get("role") == "tool":
            result = messages[i]
            call_id = result.get("tool_call_id")
            if call_id in ids and call_id not in results:
                results[call_id] = result
            else:
                unmatched.append(result)
            i += 1

        # Rebuild the turn as single-call steps: each call, then its result, in call order.
        for n, call in enumerate(calls):
            # The turn's text goes on the first step only, so it is not repeated.
            content = message.get("content") if n == 0 else None
            out.append({"role": "assistant", "content": content, "tool_calls": [call]})
            if call["id"] in results:
                out.append(results[call["id"]])
        out.extend(unmatched)  # nothing is dropped: leftovers follow the rebuilt steps
    return out
