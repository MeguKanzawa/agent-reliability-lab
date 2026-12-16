"""Metrics over a scored run: success with Wilson 95% CIs, recovery, cost, latency and pass^k.

Everything starts from trials_frame(): one row per trial (latest attempt), joining the trace,
its score and its task. The dashboard charts read the same frame.

INFRA trials (server errors) are counted in `trials` and `infra` but excluded from every rate,
token, latency and cost figure, so a flaky server never looks like a model failure or a cost.
A cell whose trials are all INFRA has n = 0 and NaN rates, never 0%.

Hypotheses (README): H1 = baseline - stress (the drop), H2 = how much of the drop RECOVERY wins
back and how often a retry succeeds, H3 = what RECOVERY costs in tokens, latency and dollars.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from arl.data.tasks import Task
from arl.evaluation.labels import FailureLabel
from arl.evaluation.scoring import (
    latest_attempts,
    read_scores,
    read_traces,
    tasks_for_run,
    trace_files,
)
from arl.storage.schema import Condition, ScoreRecord, TraceRecord

Z_95 = 1.959963984540054  # two-sided 95% normal quantile
# The default grouping: one cell per model and condition, as in the success chart.
GROUP = ("model", "condition")

# The columns of trials_frame(), in order. The dashboard relies on these names.
FRAME_COLUMNS = [
    "trial_id",
    "run_name",
    "model",
    "condition",
    "task_id",
    "template",
    "repeat",
    "success",
    "failure_label",
    "infra",
    "input_tokens",
    "output_tokens",
    "tokens",
    "latency_s",
    "cost_usd",
    "retries_used",
    "rejected_calls",
    "stop_reason",
]


def trials_frame(
    traces: Iterable[TraceRecord], scores: Iterable[ScoreRecord], tasks: Iterable[Task]
) -> pd.DataFrame:
    """One row per trial: the latest attempt's trace fields, its score and its task template.

    Raises ValueError if a trial has no score, or a score has no trial.
    """
    by_score = {score.trial_id: score for score in scores}
    templates = {task.task_id: task.template for task in tasks}
    # Same rule as scoring: only the newest trace of each trial counts.
    traces = latest_attempts(traces)
    # Traces and scores must cover the same trials; a mismatch means scores.jsonl is stale
    # (the run grew after it was scored), so it is an error, not a silent gap.
    missing = [t.trial_id for t in traces if t.trial_id not in by_score]
    extra = sorted(set(by_score) - {t.trial_id for t in traces})
    if missing or extra:
        raise ValueError(f"traces and scores differ: unscored {missing[:3]}, unknown {extra[:3]}")

    # One dict per trial, flattened from the trace and its score.
    rows = []
    for trace in traces:
        score = by_score[trace.trial_id]
        rows.append(
            {
                "trial_id": trace.trial_id,
                "run_name": trace.run_name,
                "model": trace.model,
                "condition": str(trace.condition),
                "task_id": trace.task_id,
                "template": templates.get(trace.task_id),
                "repeat": trace.repeat,
                "success": score.success,
                "failure_label": None if score.failure_label is None else str(score.failure_label),
                "infra": score.failure_label is FailureLabel.INFRA,
                "input_tokens": trace.input_tokens,
                "output_tokens": trace.output_tokens,
                "tokens": trace.input_tokens + trace.output_tokens,
                "latency_s": trace.latency_s,
                "cost_usd": trace.cost_usd,
                "retries_used": trace.retries_used,
                "rejected_calls": sum(not call.valid for call in trace.tool_calls),
                "stop_reason": str(trace.stop_reason),
            }
        )
    frame = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    # pandas' nullable boolean keeps INFRA's None as <NA> instead of turning the column into
    # objects; float64 turns a missing price into NaN, so sums skip it.
    frame["success"] = frame["success"].astype("boolean")
    frame["cost_usd"] = frame["cost_usd"].astype("float64")
    return frame


def load_run(run_dir: Path, configs_dir: Path) -> pd.DataFrame:
    """The trials frame of a scored run folder: its traces, scores.jsonl and the run's tasks.

    Raises ValueError if the folder mixes traces from more than one run.
    """
    traces = read_traces(trace_files(run_dir))
    run_names = sorted({trace.run_name for trace in traces})
    if len(run_names) != 1:
        raise ValueError(f"Expected one run in {run_dir}, found {run_names}")
    return trials_frame(traces, read_scores(run_dir), tasks_for_run(run_names[0], configs_dir))


# --- success ------------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion. (NaN, NaN) when n is 0.

    Unlike the plain p +/- z*SE interval, it stays inside [0, 1] and is not zero-width at 0 or
    n successes, which matters for small cells such as 20 pilot tasks.
    """
    # Impossible counts are a bug upstream, so they raise instead of giving a made-up interval.
    if n < 0 or not 0 <= successes <= n:
        raise ValueError(f"need 0 <= successes <= n, got {successes} of {n}")
    if n == 0:
        return math.nan, math.nan
    # The standard Wilson formula: the center is pulled toward 1/2 and the half-width never
    # collapses to 0, so 20/20 still shows how uncertain 20 trials are.
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Clamp only against float rounding: in exact arithmetic the bounds are already in [0, 1].
    return max(0.0, center - half), min(1.0, center + half)


def _scored(df: pd.DataFrame) -> pd.DataFrame:
    """The trials that count toward rates: every trial except INFRA."""
    return df[~df["infra"]]


def success_rates(df: pd.DataFrame, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """Per group: trials, infra, n (scored), successes, rate and its Wilson 95% CI.

    `trials` counts everything; `n` leaves out INFRA, and the rate is successes / n. A group
    whose trials are all INFRA gets n = 0 and a NaN rate, never 0%.
    """
    rows = []
    # sort=True keeps the rows in a stable order (by model, then condition).
    for key, group in df.groupby(list(by), sort=True):
        scored = _scored(group)
        n, successes = len(scored), int(scored["success"].sum())
        low, high = wilson_interval(successes, n)
        rows.append(
            {
                # The group's key columns first (e.g. model and condition), then the numbers.
                **dict(zip(by, key, strict=True)),
                "trials": len(group),
                "infra": int(group["infra"].sum()),
                "n": n,
                "successes": successes,
                "rate": successes / n if n else math.nan,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


# --- recovery (H1 and H2) -----------------------------------------------------------------


def recovery_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per model: the success rate in each condition, and what the retry wins back.

    - drop = baseline - stress (H1)
    - regained = recovery - stress; gap_closed = regained / drop (NaN when there is no drop)
    - retried = RECOVERY trials that used their retry; retry_rate = the share of those that
      then succeeded, with its Wilson CI (H2)
    """
    # Rate per (model, condition), looked up below for each model.
    rates = success_rates(df).set_index(["model", "condition"])["rate"]
    rows = []
    for model in sorted(df["model"].unique()):

        def rate(condition: Condition, model: str = model) -> float:
            """The model's success rate in `condition`, or NaN if it has no trials there.
            `model` is bound as a default so each loop pass keeps its own model."""
            return rates.get((model, str(condition)), math.nan)

        baseline, stress = rate(Condition.BASELINE), rate(Condition.STRESS)
        recovery = rate(Condition.RECOVERY)
        # RECOVERY trials (not INFRA) where the model got a rejected call and used its retry.
        retried = _scored(
            df[
                (df["model"] == model)
                & (df["condition"] == str(Condition.RECOVERY))
                & (df["retries_used"] > 0)
            ]
        )
        n_retried, retry_ok = len(retried), int(retried["success"].sum())
        low, high = wilson_interval(retry_ok, n_retried)
        # gap_closed only makes sense when stress hurt: with no drop (or a gain) there is no gap
        # to close, so it is NaN rather than a division by zero or a misleading ratio.
        drop = baseline - stress
        rows.append(
            {
                "model": model,
                "baseline": baseline,
                "stress": stress,
                "recovery": recovery,
                "drop": drop,
                "regained": recovery - stress,
                "gap_closed": (recovery - stress) / drop if drop > 0 else math.nan,
                "retried": n_retried,
                "retry_successes": retry_ok,
                "retry_rate": retry_ok / n_retried if n_retried else math.nan,
                "retry_ci_low": low,
                "retry_ci_high": high,
            }
        )
    return pd.DataFrame(rows)


# --- cost and latency (H3) ----------------------------------------------------------------


def cost_table(df: pd.DataFrame, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """Per group, over scored trials: tokens, p50/p95 latency, dollars and cost per success.

    Dollar figures are NaN for a model with no per-token price (self-hosted Qwen and Llama),
    never 0, so
    a free model is not shown as infinitely cheaper. tokens_per_success is comparable across
    models.
    """
    rows = []
    for key, group in df.groupby(list(by), sort=True):
        scored = _scored(group)
        successes = int(scored["success"].sum())
        tokens = int(scored["tokens"].sum())
        # min_count=1 keeps the total NaN when no trial has a price, instead of pandas' 0.
        cost = scored["cost_usd"].sum(min_count=1) if len(scored) else math.nan
        # Each figure is NaN for an empty group, so an all-INFRA cell is not shown as 0.
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "n": len(scored),
                "mean_tokens": scored["tokens"].mean() if len(scored) else math.nan,
                "total_tokens": tokens,
                "tokens_per_success": tokens / successes if successes else math.nan,
                "latency_p50": scored["latency_s"].quantile(0.5) if len(scored) else math.nan,
                "latency_p95": scored["latency_s"].quantile(0.95) if len(scored) else math.nan,
                "total_cost_usd": cost,
                "cost_per_success_usd": cost / successes if successes else math.nan,
            }
        )
    return pd.DataFrame(rows)


# --- pass^k (pilot only) ------------------------------------------------------------------


def pass_k(df: pd.DataFrame, k: int, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """pass^k per group: the chance that k independent tries at a task ALL succeed.

    Per task with n scored repeats and c successes the unbiased estimate is C(c, k) / C(n, k);
    the group's pass^k is the mean over its tasks. Tasks with fewer than k scored repeats are
    left out and counted in `tasks_skipped`. With k = 1 this is the plain success rate.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    rows = []
    for key, group in df.groupby(list(by), sort=True):
        # Per task: how many scored repeats it has (size) and how many succeeded (sum).
        per_task = _scored(group).groupby("task_id")["success"].agg(["size", "sum"])
        # C(n, k) needs n >= k, so tasks with too few repeats cannot be estimated.
        usable = per_task[per_task["size"] >= k]
        estimates = [math.comb(int(c), k) / math.comb(int(n), k) for n, c in usable.to_numpy()]
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "k": k,
                "tasks": len(usable),
                "tasks_skipped": group["task_id"].nunique() - len(usable),
                "pass_k": sum(estimates) / len(estimates) if estimates else math.nan,
            }
        )
    return pd.DataFrame(rows)


# --- failures (chart 2) -------------------------------------------------------------------


def failure_counts(df: pd.DataFrame, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """Per group and failure label: how many trials failed that way, and their share of the
    group's scored trials. INFRA is listed too, with share NaN since it is not scored."""
    # Count trials per group and label (successes have no label, so they drop out here).
    failed = df[df["failure_label"].notna()]
    counts = failed.groupby([*by, "failure_label"]).size().rename("count").reset_index()
    # The denominator: scored (non-INFRA) trials per group, joined onto each count.
    scored = _scored(df).groupby(list(by)).size().rename("scored").reset_index()
    out = counts.merge(scored, on=list(by), how="left")
    # INFRA is not scored, so a share of the scored trials would be meaningless for it.
    out["share"] = (out["count"] / out["scored"]).where(out["failure_label"] != "INFRA")
    return out.drop(columns="scored").sort_values([*by, "failure_label"]).reset_index(drop=True)
