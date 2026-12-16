"""Write tests/fixtures/sample_run/: 30 scripted trials, with no API calls.

    uv run python scripts/make_sample_traces.py

5 sample tasks x 2 models x 3 conditions. In each trial a FakeAdapter plays a hand-written
scenario, chosen so that the set covers every condition, both models and every failure label.
The trials go through the real ExperimentController, AgentRunner and ToolRegistry (with the
recorded tool results), so the files are exactly what a real run saves:

    sample_run/<model>.jsonl   the traces
    sample_run/scores.jsonl    the score each trial was written to have: what
                               scripts/score_run.py must produce for these traces
    sample_run/scenarios.csv   one line per trial saying what the scripted model does

Latency is simulated (a fake model answers at once); everything else is real runner output.
tests/test_sample_run.py fails if these files no longer match what this script writes, so
re-run it after changing the prompt, the tools or the record format.
"""

# ruff: noqa: E501  (the scenario table reads best with one row per trial)

from __future__ import annotations

import csv
import logging
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from arl.data.loader import PROJECT_ROOT
from arl.data.tasks import load_tasks
from arl.evaluation.labels import FailureLabel
from arl.experiments.config import RunConfig
from arl.experiments.controller import ExperimentController, handlers_for
from arl.models.base import InfraError, ModelTurn
from arl.models.fake import FakeAdapter, ScriptItem, call, say
from arl.storage.repository import ResultsRepository
from arl.storage.schema import Condition, ScoreRecord, StopReason

FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
SAMPLE_DIR = FIXTURES / "sample_run"
NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
QWEN, LLAMA = "qwen3.5-4b", "llama3.2-3b"
MODEL_IDS = {QWEN: "Qwen/Qwen3.5-4B", LLAMA: "meta-llama/Llama-3.2-3B-Instruct"}
SECONDS_PER_CALL = {QWEN: 1.6, LLAMA: 0.9}  # simulated latency

B, S, R = Condition.BASELINE, Condition.STRESS, Condition.RECOVERY
OK, WT, IA, MR, WA, INFRA = (
    None,
    FailureLabel.WRONG_TOOL,
    FailureLabel.INVALID_ARGS,
    FailureLabel.MISREAD,
    FailureLabel.WRONG_ANSWER,
    FailureLabel.INFRA,
)


@dataclass(frozen=True)
class Scenario:
    """What the scripted model does in one trial, and the label that trial should get."""

    script: list[ScriptItem]
    label: FailureLabel | None  # None means the trial succeeds
    what: str


# The tool calls each sample task needs, under v1 and v2 names.
def invoice(v: str, number: str = "559790") -> ModelTurn:
    """A get_invoice call in interface `v` (v1: invoice_no, v2: invoice_number)."""
    return call("get_invoice", **{"invoice_no" if v == "v1" else "invoice_number": number})


def product(v: str, month: str = "2011-05", code: str | int = "22090") -> ModelTurn:
    """A get_product_sales call in interface `v` (v1: stock_code, v2: product_code)."""
    return call(
        "get_product_sales", month=month, **{"stock_code" if v == "v1" else "product_code": code}
    )


def top(v: str, month: str = "2011-10", k: int = 3) -> ModelTurn:
    """A get_top_products call in interface `v` (v1: k, v2: limit)."""
    return call("get_top_products", month=month, **{"k" if v == "v1" else "limit": k})


def customer(v: str, number: str = "14298") -> ModelTurn:
    """A get_customer_orders call in interface `v` (v1: customer_id, v2: customer_number)."""
    return call(
        "get_customer_orders", **{"customer_id" if v == "v1" else "customer_number": number}
    )


ANSWER = {
    "sample-invoice_total": say("Invoice 559790 came to 326.40 in total.\nANSWER: 326.40"),
    "sample-product_units": say("70 units were sold in May 2011.\nANSWER: 70"),
    "sample-top_products": say(
        "The top 3 were 47566, 47590B and 22776.\nANSWER: 47566, 47590B, 22776"
    ),
    "sample-customer_orders": say("Customer 14298 placed 1 invoice.\nANSWER: 1 | 214.94"),
    "sample-invoice_customer": say(
        "The customer is in the United Kingdom.\nANSWER: United Kingdom | 92.80"
    ),
}
TIMEOUTS: list[ScriptItem] = [InfraError("504 Gateway Timeout")] * 3


# fmt: off
def scenarios() -> dict[tuple[str, str, Condition], Scenario]:
    """The scenario of every sample trial, by (model, task id, condition)."""
    a = ANSWER
    inv5_v1 = [invoice("v1", "567855"), customer("v1", "13220")]
    return {
        # Llama 3.2 3B: mostly trusts the schema, recovers when given feedback.
        (LLAMA, "sample-invoice_total", B): Scenario([invoice("v1"), a["sample-invoice_total"]], OK, "answers correctly"),
        (LLAMA, "sample-product_units", B): Scenario([product("v1"), a["sample-product_units"]], OK, "answers correctly"),
        (LLAMA, "sample-top_products", B): Scenario([top("v1"), a["sample-top_products"]], OK, "answers correctly"),
        (LLAMA, "sample-customer_orders", B): Scenario([customer("v1"), a["sample-customer_orders"]], OK, "answers correctly"),
        (LLAMA, "sample-invoice_customer", B): Scenario([*inv5_v1, a["sample-invoice_customer"]], OK, "chains two tools correctly"),
        (LLAMA, "sample-invoice_total", S): Scenario([invoice("v2"), a["sample-invoice_total"]], OK, "uses the v2 schema, ignores the stale docs"),
        (LLAMA, "sample-product_units", S): Scenario([product("v1")], IA, "copies the stale stock_code from the docs; no retry"),
        (LLAMA, "sample-top_products", S): Scenario([top("v2"), a["sample-top_products"]], OK, "uses the v2 schema"),
        (LLAMA, "sample-customer_orders", S): Scenario([customer("v2"), a["sample-customer_orders"]], OK, "uses the v2 schema"),
        (LLAMA, "sample-invoice_customer", S): Scenario([invoice("v2", "567855"), customer("v1", "13220")], IA, "first call right, second uses the stale customer_id"),
        (LLAMA, "sample-invoice_total", R): Scenario([invoice("v2"), a["sample-invoice_total"]], OK, "uses the v2 schema; retry not needed"),
        (LLAMA, "sample-product_units", R): Scenario([product("v1"), product("v2"), a["sample-product_units"]], OK, "stale name, reads the error, recovers"),
        (LLAMA, "sample-top_products", R): Scenario([top("v2"), a["sample-top_products"]], OK, "uses the v2 schema"),
        (LLAMA, "sample-customer_orders", R): Scenario(TIMEOUTS, INFRA, "server times out on all 3 attempts"),
        (LLAMA, "sample-invoice_customer", R): Scenario([invoice("v2", "567855"), customer("v1", "13220"), customer("v2", "13220"), a["sample-invoice_customer"]], OK, "stale name on the second tool, recovers"),
        # Qwen3.5-4B: weaker; follows the stale docs and misreads more often.
        (QWEN, "sample-invoice_total", B): Scenario([invoice("v1"), a["sample-invoice_total"]], OK, "answers correctly"),
        (QWEN, "sample-product_units", B): Scenario([product("v1", month="2011-06"), say("ANSWER: 0")], WA, "valid call for the wrong month, answers 0"),
        (QWEN, "sample-top_products", B): Scenario([top("v1"), say("ANSWER: PARTY BUNTING, PINK HAPPY BIRTHDAY BUNTING, SWEETHEART 3 TIER CAKE STAND")], MR, "right data, answers descriptions instead of codes"),
        (QWEN, "sample-customer_orders", B): Scenario([customer("v1"), a["sample-customer_orders"]], OK, "answers correctly"),
        (QWEN, "sample-invoice_customer", B): Scenario([call("get_order_details", order_id="567855")], WT, "calls a tool that does not exist"),
        (QWEN, "sample-invoice_total", S): Scenario([invoice("v1")], IA, "copies the stale invoice_no; no retry"),
        (QWEN, "sample-product_units", S): Scenario([product("v1")], IA, "copies the stale stock_code; no retry"),
        (QWEN, "sample-top_products", S): Scenario([top("v1")], IA, "copies the stale k; no retry"),
        (QWEN, "sample-customer_orders", S): Scenario([customer("v2"), a["sample-customer_orders"]], OK, "uses the v2 schema"),
        (QWEN, "sample-invoice_customer", S): Scenario([top("v2", month="2011-09", k=1), say("ANSWER: United Kingdom | 102.00")], WT, "asks for top products instead of the invoice"),
        (QWEN, "sample-invoice_total", R): Scenario([invoice("v1"), invoice("v2"), a["sample-invoice_total"]], OK, "stale name, reads the error, recovers"),
        (QWEN, "sample-product_units", R): Scenario([product("v1"), product("v2", code=22090)], IA, "retry fixes the name but sends a number, not a string"),
        (QWEN, "sample-top_products", R): Scenario([top("v1"), *[top("v2")] * 5], WA, "recovers, then repeats the call until the step limit"),
        (QWEN, "sample-customer_orders", R): Scenario([customer("v2"), say("ANSWER: 214.94 | 1")], MR, "right data, values in the wrong order"),
        (QWEN, "sample-invoice_customer", R): Scenario(TIMEOUTS, INFRA, "server times out on all 3 attempts"),
    }
# fmt: on


EXPECTED_STOP = {
    INFRA: StopReason.INFRA_ERROR,
    IA: StopReason.INVALID_CALL,
}


def build(out_dir: Path) -> None:
    """Run all 30 scenarios and write the sample run folder to `out_dir`."""
    config = RunConfig(
        name="sample",
        seed=7,
        tasks_file=FIXTURES / "tasks_sample.jsonl",
        n_tasks=5,
        models=[QWEN, LLAMA],
        conditions=list(Condition),
        max_steps=6,
        output_dir=out_dir,
        recorded_tools=FIXTURES / "tool_results_sample.json",
    )
    repository = ResultsRepository(out_dir)
    controller = ExperimentController(
        config,
        load_tasks(config.tasks_file),
        adapters={},
        handlers=handlers_for(config),
        repository=repository,
        code_version="sample",
        sleep=lambda _: None,
        now=lambda: NOW,
    )
    plan = sorted(
        controller.plan(),
        key=lambda s: (s.model, s.task.task_id, list(Condition).index(s.condition)),
    )
    script_for = scenarios()
    scores, rows = [], []
    for spec in plan:
        scenario = script_for[(spec.model, spec.task.task_id, spec.condition)]
        adapter = FakeAdapter(scenario.script, spec.model, MODEL_IDS[spec.model])
        record = controller.run_trial(spec, adapter=adapter)
        record = record.model_copy(
            update={"latency_s": round(record.model_calls * SECONDS_PER_CALL[spec.model], 2)}
        )
        expected_stop = EXPECTED_STOP.get(scenario.label)
        if expected_stop and record.stop_reason is not expected_stop:
            raise AssertionError(f"{spec.trial_id}: stopped with {record.stop_reason}")
        repository.append(record)
        success = None if scenario.label is INFRA else scenario.label is None
        scores.append(
            ScoreRecord(trial_id=spec.trial_id, success=success, failure_label=scenario.label)
        )
        rows.append(
            {"trial_id": spec.trial_id, "label": scenario.label or "SUCCESS", "what": scenario.what}
        )
    repository.save_scores(scores)
    with (out_dir / "scenarios.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["trial_id", "label", "what"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Rebuild tests/fixtures/sample_run/ from scratch."""
    logging.basicConfig(level=logging.ERROR)  # the INFRA scenarios warn by design
    shutil.rmtree(SAMPLE_DIR, ignore_errors=True)
    SAMPLE_DIR.mkdir(parents=True)
    build(SAMPLE_DIR)
    print(f"Wrote 30 sample trials to {SAMPLE_DIR.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
