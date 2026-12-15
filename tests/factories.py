"""Builds TraceRecords for scoring and metrics tests, following arl.storage.schema.

Person B's tests/fixtures/traces_sample.jsonl will hold real FakeAdapter traces; until it lands,
these hand-built ones exercise every branch of the classifier and the metrics.
"""

from __future__ import annotations

from typing import Any

from arl.storage.schema import TraceRecord

# (tool name, arguments, valid, error_kind)
Call = tuple[str, dict[str, Any], bool, str | None]


def make_trace(
    task_id: str,
    *,
    calls: list[Call] = (),
    stop: str = "answered",
    final_answer: str | None = None,
    condition: str = "baseline",
    model: str = "llama3.2-3b",
    run: str = "pilot",
    repeat: int = 0,
    attempt: int = 1,
    retries: int = 0,
    infra_error: str | None = None,
    input_tokens: int = 100,
    output_tokens: int = 20,
    latency_s: float = 1.0,
    cost_usd: float | None = 0.001,
    interface_version: str | None = None,
    started_at: str = "2026-12-11T14:00:00+00:00",
) -> TraceRecord:
    version = interface_version or ("v1" if condition == "baseline" else "v2")
    return TraceRecord(
        trial_id=f"{run}:{model}:{task_id}:{condition}:r{repeat}",
        run_name=run,
        model=model,
        condition=condition,
        task_id=task_id,
        repeat=repeat,
        interface_version=version,
        shown_version=version,
        messages=[{"role": "user", "content": "question"}],
        tool_calls=[
            {
                "step": step,
                "id": f"c{step}",
                "name": name,
                "arguments": arguments,
                "valid": valid,
                "error": None if valid else "rejected",
                "error_kind": error_kind,
            }
            for step, (name, arguments, valid, error_kind) in enumerate(calls)
        ],
        retries_used=retries,
        final_answer=final_answer,
        stop_reason=stop,
        infra_error=infra_error,
        model_calls=len(calls) + 1,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=latency_s,
        cost_usd=cost_usd,
        attempt=attempt,
        seed=7,
        started_at=started_at,
        code_version="test",
    )
