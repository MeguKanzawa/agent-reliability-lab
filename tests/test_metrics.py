"""Tests for arl.evaluation.metrics, against values computed by hand.

The test frame has 2 models x 3 conditions. Its rows are written out below so every expected
number can be checked by eye. The "qwen / stress" cell has zero successes and the
"qwen / baseline" cell is all INFRA, the two edge cases the split guide names.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from factories import make_trace

from arl.data.tasks import load_tasks
from arl.evaluation import metrics
from arl.evaluation.classifier import score_trial
from arl.evaluation.metrics import wilson_interval

FIXTURES = Path(__file__).parent / "fixtures"


def row(model, condition, success, *, label=None, tokens=100, latency=1.0, cost=0.01, retries=0):
    infra = label == "INFRA"
    return {
        "trial_id": f"{model}:{condition}:{len(ROWS)}",
        "model": model,
        "condition": condition,
        "task_id": f"t{len(ROWS) % 4}",
        "success": None if infra else success,
        "failure_label": label if label else (None if success else "WRONG_ANSWER"),
        "infra": infra,
        "tokens": tokens,
        "latency_s": latency,
        "cost_usd": cost,
        "retries_used": retries,
    }


ROWS: list[dict] = []
for spec in [
    # gpt: baseline 4/4, stress 1/4, recovery 3/4 (2 of the 3 retried trials succeed)
    *[("gpt", "baseline", True, {"latency": lat}) for lat in (1.0, 2.0, 3.0, 4.0)],
    ("gpt", "stress", True, {}),
    *[("gpt", "stress", False, {"label": "INVALID_ARGS"})] * 3,
    ("gpt", "recovery", True, {"tokens": 300, "cost": 0.03, "retries": 1}),
    ("gpt", "recovery", True, {"tokens": 300, "cost": 0.03, "retries": 1}),
    ("gpt", "recovery", True, {"tokens": 100, "cost": 0.01}),
    ("gpt", "recovery", False, {"tokens": 300, "cost": 0.03, "retries": 1, "label": "MISREAD"}),
    # qwen: baseline all INFRA, stress 0/2 (+1 INFRA), recovery 1/2; no dollar price
    *[("qwen", "baseline", None, {"label": "INFRA", "cost": None})] * 2,
    *[("qwen", "stress", False, {"label": "INVALID_ARGS", "cost": None})] * 2,
    ("qwen", "stress", None, {"label": "INFRA", "cost": None}),
    ("qwen", "recovery", True, {"cost": None, "retries": 1}),
    ("qwen", "recovery", False, {"cost": None, "label": "WRONG_TOOL"}),
]:
    model, condition, success, kwargs = spec
    ROWS.append(row(model, condition, success, **kwargs))

DF = pd.DataFrame(ROWS).astype({"success": "boolean", "cost_usd": "float64"})


def cell(table: pd.DataFrame, model: str, condition: str) -> pd.Series:
    match = table[(table["model"] == model) & (table["condition"] == condition)]
    assert len(match) == 1
    return match.iloc[0]


# --- Wilson interval ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        (5, 10, 0.236593, 0.763407),  # symmetric around 0.5
        (0, 10, 0.0, 0.277533),  # z^2 / (n + z^2)
        (10, 10, 0.722467, 1.0),
        (1, 4, 0.045587, 0.699358),
    ],
)
def test_wilson_matches_hand_computed_values(successes, n, low, high):
    assert wilson_interval(successes, n) == pytest.approx((low, high), abs=1e-6)


def test_wilson_is_nan_for_an_empty_cell():
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


@pytest.mark.parametrize(("successes", "n"), [(-1, 4), (5, 4), (0, -1)])
def test_wilson_rejects_impossible_counts(successes, n):
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


# --- success rates ------------------------------------------------------------------------


def test_success_rates_per_cell():
    table = metrics.success_rates(DF)
    gpt_stress = cell(table, "gpt", "stress")
    assert (gpt_stress["n"], gpt_stress["successes"], gpt_stress["rate"]) == (4, 1, 0.25)
    assert (gpt_stress["ci_low"], gpt_stress["ci_high"]) == pytest.approx(
        (0.045587, 0.699358), abs=1e-6
    )
    assert cell(table, "gpt", "baseline")["rate"] == 1.0


def test_zero_success_cell_has_rate_zero_and_a_real_interval():
    qwen_stress = cell(metrics.success_rates(DF), "qwen", "stress")
    assert (qwen_stress["trials"], qwen_stress["infra"], qwen_stress["n"]) == (3, 1, 2)
    assert qwen_stress["rate"] == 0.0
    assert qwen_stress["ci_low"] == 0.0
    assert qwen_stress["ci_high"] == pytest.approx(0.657620, abs=1e-6)  # z^2 / (2 + z^2)


def test_all_infra_cell_has_no_rate_rather_than_zero():
    qwen_base = cell(metrics.success_rates(DF), "qwen", "baseline")
    assert (qwen_base["trials"], qwen_base["infra"], qwen_base["n"]) == (2, 2, 0)
    assert math.isnan(qwen_base["rate"])
    assert math.isnan(qwen_base["ci_low"])


def test_success_rates_by_another_column():
    table = metrics.success_rates(DF, by=["model"])
    assert cell_by_model(table, "gpt")["rate"] == 8 / 12


def cell_by_model(table, model):
    return table[table["model"] == model].iloc[0]


# --- recovery -----------------------------------------------------------------------------


def test_recovery_table_for_gpt():
    gpt = cell_by_model(metrics.recovery_table(DF), "gpt")
    assert (gpt["baseline"], gpt["stress"], gpt["recovery"]) == (1.0, 0.25, 0.75)
    assert gpt["drop"] == 0.75
    assert gpt["regained"] == 0.5
    assert gpt["gap_closed"] == pytest.approx(2 / 3)
    assert (gpt["retried"], gpt["retry_successes"]) == (3, 2)
    assert gpt["retry_rate"] == pytest.approx(2 / 3)


def test_recovery_table_without_a_baseline_has_no_gap_closed():
    qwen = cell_by_model(metrics.recovery_table(DF), "qwen")
    assert math.isnan(qwen["baseline"])  # all INFRA
    assert math.isnan(qwen["drop"])
    assert math.isnan(qwen["gap_closed"])
    assert (qwen["stress"], qwen["recovery"], qwen["regained"]) == (0.0, 0.5, 0.5)
    assert (qwen["retried"], qwen["retry_rate"]) == (1, 1.0)


def test_recovery_table_with_no_drop_has_no_gap_closed():
    flat = DF[DF["model"] == "gpt"].assign(success=True, failure_label=None)
    assert math.isnan(cell_by_model(metrics.recovery_table(flat), "gpt")["gap_closed"])


# --- cost and latency ---------------------------------------------------------------------


def test_cost_table_for_gpt_recovery():
    gpt = cell(metrics.cost_table(DF), "gpt", "recovery")
    assert gpt["n"] == 4
    assert gpt["total_tokens"] == 1000
    assert gpt["mean_tokens"] == 250
    assert gpt["tokens_per_success"] == pytest.approx(1000 / 3)
    assert gpt["total_cost_usd"] == pytest.approx(0.10)
    assert gpt["cost_per_success_usd"] == pytest.approx(0.10 / 3)


def test_latency_percentiles_interpolate():
    gpt = cell(metrics.cost_table(DF), "gpt", "baseline")  # latencies 1, 2, 3, 4
    assert gpt["latency_p50"] == 2.5
    assert gpt["latency_p95"] == pytest.approx(3.85)


def test_model_without_price_has_nan_dollars_not_zero():
    qwen = cell(metrics.cost_table(DF), "qwen", "recovery")
    assert math.isnan(qwen["total_cost_usd"])
    assert math.isnan(qwen["cost_per_success_usd"])
    assert qwen["tokens_per_success"] == 200


def test_cost_table_excludes_infra_and_handles_an_empty_cell():
    qwen_base = cell(metrics.cost_table(DF), "qwen", "baseline")
    assert qwen_base["n"] == 0
    assert qwen_base["total_tokens"] == 0
    assert all(
        math.isnan(qwen_base[c])
        for c in ("mean_tokens", "latency_p50", "latency_p95", "total_cost_usd")
    )


# --- pass^k -------------------------------------------------------------------------------


def k_frame(outcomes: dict[str, list[bool]]) -> pd.DataFrame:
    rows = [
        {"model": "m", "condition": "baseline", "task_id": task, "success": ok, "infra": False}
        for task, results in outcomes.items()
        for ok in results
    ]
    return pd.DataFrame(rows).astype({"success": "boolean"})


def test_pass_k_with_exactly_k_repeats_is_the_all_succeed_share():
    df = k_frame({"a": [True] * 3, "b": [True, True, False], "c": [False] * 3})
    result = metrics.pass_k(df, 3).iloc[0]
    assert result["pass_k"] == pytest.approx(1 / 3)
    assert (result["tasks"], result["tasks_skipped"]) == (3, 0)


def test_pass_k_unbiased_estimate_with_more_repeats():
    # 4 repeats, 3 successes: C(3,2)/C(4,2) = 3/6
    assert metrics.pass_k(k_frame({"a": [True, True, True, False]}), 2).iloc[0]["pass_k"] == 0.5


def test_pass_1_is_the_success_rate():
    df = k_frame({"a": [True, False], "b": [True, True]})
    assert metrics.pass_k(df, 1).iloc[0]["pass_k"] == 0.75


def test_pass_k_skips_tasks_with_too_few_repeats():
    result = metrics.pass_k(k_frame({"a": [True] * 3, "b": [True]}), 3).iloc[0]
    assert (result["tasks"], result["tasks_skipped"], result["pass_k"]) == (1, 1, 1.0)


def test_pass_k_is_nan_when_no_task_has_enough_repeats():
    assert math.isnan(metrics.pass_k(k_frame({"a": [True]}), 3).iloc[0]["pass_k"])


def test_pass_k_rejects_k_below_one():
    with pytest.raises(ValueError):
        metrics.pass_k(k_frame({"a": [True]}), 0)


# --- failure counts -----------------------------------------------------------------------


def test_failure_counts_and_shares():
    table = metrics.failure_counts(DF)
    gpt_stress = table[(table["model"] == "gpt") & (table["condition"] == "stress")]
    assert gpt_stress[["failure_label", "count"]].values.tolist() == [["INVALID_ARGS", 3]]
    assert gpt_stress["share"].iloc[0] == 0.75
    qwen_infra = table[(table["model"] == "qwen") & (table["failure_label"] == "INFRA")]
    assert qwen_infra["count"].sum() == 3
    assert qwen_infra["share"].isna().all()


# --- trials_frame -------------------------------------------------------------------------


TASKS = load_tasks(FIXTURES / "tasks_sample.jsonl")
CALL = ("get_invoice", {"invoice_no": "559790"}, True, None)


def test_trials_frame_joins_traces_scores_and_tasks():
    task = next(t for t in TASKS if t.template == "invoice_total")
    traces = [
        make_trace(task.task_id, calls=[CALL], final_answer="ANSWER: 326.40", cost_usd=None),
        make_trace(task.task_id, condition="stress", stop="infra_error", infra_error="503"),
    ]
    scores = [score_trial(t, task) for t in traces]
    df = metrics.trials_frame(traces, scores, TASKS)
    assert list(df.columns) == metrics.FRAME_COLUMNS
    assert df["template"].tolist() == ["invoice_total", "invoice_total"]
    assert df["success"].tolist() == [True, pd.NA]
    assert df["infra"].tolist() == [False, True]
    assert df["tokens"].tolist() == [120, 120]
    assert math.isnan(df["cost_usd"].iloc[0])


def test_trials_frame_counts_rejected_calls():
    task = next(t for t in TASKS if t.template == "invoice_total")
    stale = ("get_invoice", {"invoice_no": "559790"}, False, "invalid_arguments")
    trace = make_trace(task.task_id, condition="stress", calls=[stale], stop="invalid_call")
    df = metrics.trials_frame([trace], [score_trial(trace, task)], TASKS)
    assert df["rejected_calls"].tolist() == [1]
    assert df["failure_label"].tolist() == ["INVALID_ARGS"]


def test_trials_frame_rejects_mismatched_scores():
    task = TASKS[0]
    trace = make_trace(task.task_id, final_answer="ANSWER: 326.40")
    with pytest.raises(ValueError, match="unscored"):
        metrics.trials_frame([trace], [], TASKS)
