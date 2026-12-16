"""The dashboard's tabs: Experiment, Results, Failures and Data. app.py calls render().

The dashboard only replays saved runs: everything here reads results through
ResultsRepository and never calls a model, so it needs no server or API key. Runs are made
with scripts/run_experiment.py and graded with scripts/score_run.py. The charts come from
arl.dashboard.charts, drawn from the same columns as arl.evaluation.metrics.trials_frame().
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from arl.agents.tools import RENAMES
from arl.dashboard import charts
from arl.data.loader import PROJECT_ROOT, RAW_PATH, load_raw
from arl.data.processor import clean
from arl.evaluation import metrics
from arl.evaluation.labels import FailureLabel
from arl.experiments import analysis
from arl.experiments.perturb import PerturbationEngine, StressMode
from arl.storage.repository import ResultsRepository, traces_to_frame
from arl.storage.schema import Condition, TraceRecord

RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLE_RUN = PROJECT_ROOT / "tests" / "fixtures" / "sample_run"
SAMPLE_LABEL = "sample run (scripted, not results)"
CLEANING_REPORT = RESULTS_DIR / "final" / "cleaning_report.csv"
REVENUE_TABLE = RESULTS_DIR / "final" / "revenue_by_month.csv"
NO_SCORES = "This run has no scores yet. Score it with scripts/score_run.py."
STALE_SCHEMA_NOTE = (
    "In this run, STRESS and RECOVERY show the v1 tool schemas but accept only v2, like a "
    "client built for an old version of an API. A call that follows the shown schema is "
    "rejected. In RECOVERY, the error lists the v2 parameters and the model gets one retry."
)
MEASURES_NOTE = (
    "Old-name trials: a call used a v1 parameter name while v2 was enforced. Used the retry: a "
    "call was rejected and the model tried again (RECOVERY only). Next call valid: its next "
    "call to that tool passed the check. Old name fixed: of the retries after a v1 name, how "
    "many dropped it. Format-free: success if a missing ANSWER line is forgiven."
)
NO_CONFIG = "No config in configs/ has this run's name, so the measures below need its tasks."
CONDITION_ORDER = [c.value for c in Condition]
EXPLORER_COLUMNS = [
    "model",
    "task_id",
    "condition",
    "success",
    "failure_label",
    "stop_reason",
    "tool_call_count",
    "invalid_call_count",
    "retries_used",
    "latency_s",
    "trial_id",
]


# --- loading ------------------------------------------------------------------------------


def find_runs(results_dir: Path) -> dict[str, Path]:
    """Run folders under `results_dir` that hold traces (final first), then the sample run."""
    folders = {p.parent for p in results_dir.rglob("*.jsonl")} if results_dir.is_dir() else set()
    found = sorted(
        (f for f in folders if ResultsRepository(f).trace_files()),
        key=lambda f: (f.name != "final", f.as_posix()),
    )
    runs = {f"{results_dir.name}/{f.relative_to(results_dir).as_posix()}": f for f in found}
    runs[SAMPLE_LABEL] = SAMPLE_RUN
    return runs


def run_stamp(run_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Name, change time and size of each file of a run: a new trial changes it."""
    return tuple(
        (p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(run_dir.glob("*.jsonl"))
    )


@st.cache_data(show_spinner="Loading the run...")
def load_run(run_dir: str, stamp: tuple) -> tuple[pd.DataFrame, dict[str, TraceRecord]]:
    """One row per trial (FRAME_COLUMNS), and every trace by trial id. `stamp` (run_stamp)
    is part of the cache key, so the run reloads when one of its files changes."""
    repository = ResultsRepository(Path(run_dir))
    records = repository.load_traces()
    frame = traces_to_frame(records, repository.load_scores())
    return frame, {record.trial_id: record for record in records}


@st.cache_resource(show_spinner="Cleaning the data (about 30 s)...")
def clean_sales(raw_path: str) -> pd.DataFrame:
    """The cleaned sales data, cached for all sessions so the slow cleaning runs once."""
    return clean(load_raw(raw_path))[0]


# --- tables -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Filters:
    """The sidebar's choices. Every chart and table uses the trials they keep."""

    models: list[str]
    conditions: list[str]
    templates: list[str]

    def apply(self, trials: pd.DataFrame) -> pd.DataFrame:
        """The trials whose model, condition and task type are all picked."""
        keep = (
            trials["model"].isin(self.models)
            & trials["condition"].isin(self.conditions)
            & trials["template"].isin(self.templates)
        )
        return trials[keep]


def is_scored(trials: pd.DataFrame) -> pd.Series:
    """True for a trial with a score: a success flag, or a label (INFRA has only a label)."""
    return trials["success"].notna() | trials["failure_label"].notna()


def chart_rows(trials: pd.DataFrame, filters: Filters) -> pd.DataFrame:
    """The scored trials the charts read, with the columns metrics.trials_frame() adds.

    Every filter is applied except the model one: the charts take the models as an argument,
    so each model keeps its color whichever other models are shown.
    """
    rows = trials[
        is_scored(trials)
        & trials["condition"].isin(filters.conditions)
        & trials["template"].isin(filters.templates)
    ]
    return rows.assign(
        infra=rows["failure_label"].eq(FailureLabel.INFRA.value),
        tokens=rows["input_tokens"] + rows["output_tokens"],
        cost_usd=rows["cost_usd"].astype("float64"),
    )


def chosen(picked: list[str], everything: Iterable[str]) -> list[str] | None:
    """None when every option is picked, so a chart's subtitle says "all"."""
    return None if set(everything) <= set(picked) else picked


def conditions_table(mode: StressMode = "stale_docs") -> pd.DataFrame:
    """What each condition shows and accepts, read from the PerturbationEngine itself."""
    engine = PerturbationEngine(mode=mode)
    rows = []
    for condition in Condition:
        setup = engine.apply(condition)
        rows.append(
            {
                "condition": condition.value.upper(),
                "examples in the prompt": "v1",
                "tool schemas shown": setup.shown_version,
                "arguments accepted": setup.enforced_version,
                "retries after a rejected call": setup.retry_budget,
            }
        )
    return pd.DataFrame(rows)


def run_stress_mode(run_dir: Path, trials: pd.DataFrame) -> StressMode:
    """The stress mode a run used, from its metadata. A run saved without the setting used
    the default, "stale_docs"."""
    repository = ResultsRepository(run_dir)
    for model in sorted(set(trials.get("model", []))):
        if repository.read_meta(str(model)).get("config", {}).get("stress_mode") == "stale_schema":
            return "stale_schema"
    return "stale_docs"


def renames_table() -> pd.DataFrame:
    """One row per renamed parameter: the tool, its v1 name and its v2 name."""
    return pd.DataFrame(
        [
            {"tool": tool, "v1 parameter": old, "v2 parameter": new}
            for tool, renames in RENAMES.items()
            for old, new in renames.items()
        ]
    )


def outcome_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Per model and condition: trials, and how many succeeded, failed or have no outcome."""
    success = trials["success"]
    counts = pd.DataFrame(
        {
            "model": trials["model"],
            "condition": pd.Categorical(trials["condition"], CONDITION_ORDER, ordered=True),
            "succeeded": success.eq(True).fillna(False).astype(int),
            "failed": success.eq(False).fillna(False).astype(int),
            "INFRA or unscored": success.isna().astype(int),
        }
    )
    table = counts.groupby(["model", "condition"], observed=True).sum()
    table.insert(0, "trials", table.sum(axis=1))
    return table.reset_index()


def run_facts(run_dir: Path, trials: pd.DataFrame) -> pd.DataFrame:
    """Per model: its model id (from the run's metadata), trials, dates and code versions."""
    repository = ResultsRepository(run_dir)
    rows = []
    for model, mine in trials.groupby("model"):
        meta = repository.read_meta(str(model))
        rows.append(
            {
                "model": model,
                "model id": meta.get("model_id", "-"),
                "trials": len(mine),
                "first trial": mine["started_at"].min(),
                "last trial": mine["started_at"].max(),
                "code versions": ", ".join(sorted(mine["code_version"].unique())),
            }
        )
    return pd.DataFrame(rows)


def outcome_text(success: Any, failure_label: Any) -> str:
    """The failure label if there is one, else "success", "failed" or "not scored"."""
    if not pd.isna(failure_label):
        return str(failure_label)
    if pd.isna(success):
        return "not scored"
    return "success" if success else "failed"


def trial_label(row: pd.Series) -> str:
    """How a trial reads in the "Open a trial" picker: model, task, condition and outcome."""
    outcome = outcome_text(row["success"], row["failure_label"])
    return f"{row['model']} · {row['task_id']} · {row['condition']} · {outcome}"


def pretty_json(text: Any) -> str:
    """JSON indented for reading; anything that is not JSON comes back as plain text."""
    try:
        return json.dumps(json.loads(text), indent=2)
    except (TypeError, ValueError):
        return str(text)


def _condition_order(column: pd.Series) -> pd.Series:
    """Sort key: conditions in experiment order (baseline, stress, recovery), others as is."""
    if column.name == "condition":
        return column.map(CONDITION_ORDER.index)
    return column


def show_path(path: Path) -> str:
    """`path` relative to the project folder if it is inside it, else as it is."""
    return (
        path.relative_to(PROJECT_ROOT).as_posix()
        if path.is_relative_to(PROJECT_ROOT)
        else str(path)
    )


# --- pieces of the page -------------------------------------------------------------------


def show_chart(figure: go.Figure, key: str, numbers: pd.DataFrame | None = None) -> None:
    """A chart in its own colors (theme=None keeps them), and the numbers behind it: some
    light-mode colors are faint on white, so the values are also readable as a table."""
    st.plotly_chart(figure, theme=None, width="stretch", key=f"chart_{key}")
    if numbers is not None and not numbers.empty:
        with st.expander("Numbers behind this chart"):
            st.dataframe(numbers, hide_index=True)


def render_message(message: dict[str, Any]) -> None:
    """One message of a trace: the system prompt in an expander, the rest as chat."""
    role, content = message["role"], message.get("content")
    if role == "system":
        with st.expander("System prompt"):
            st.text(content)
    elif role == "user":
        with st.chat_message("user"):
            st.text(content)
    elif role == "assistant":
        with st.chat_message("assistant"):
            if content:
                st.text(content)
            for call in message.get("tool_calls") or []:
                function = call["function"]
                st.code(f"{function['name']}({function['arguments']})", language="python")
    else:  # a tool result, or the error the registry sent back
        with st.chat_message("tool", avatar=":material/build:"):
            st.code(pretty_json(content), language="json")


def render_trace(
    record: TraceRecord,
    success: Any = None,
    failure_label: Any = None,
) -> None:
    """One trial: its outcome, the whole conversation, every tool call and the final answer."""
    columns = st.columns(5)
    columns[0].metric("Outcome", outcome_text(success, failure_label))
    columns[1].metric("Stop reason", record.stop_reason.value)
    columns[2].metric("Model calls", record.model_calls)
    columns[3].metric("Tokens", f"{record.input_tokens + record.output_tokens:,}")
    columns[4].metric("Time", f"{record.latency_s:.1f} s")
    facts = [
        record.trial_id,
        f"tools shown {record.shown_version}, accepted {record.interface_version}",
        f"retries used {record.retries_used}",
        f"attempt {record.attempt}",
    ]
    if record.cost_usd is not None:
        facts.append(f"{record.cost_usd:.5f} USD")
    st.caption(" · ".join(facts))

    for message in record.messages:
        render_message(message)
    if record.tool_calls:
        rejected = sum(not call.valid for call in record.tool_calls)
        with st.expander(f"Tool calls: {len(record.tool_calls)}, {rejected} rejected"):
            rows = [
                {**call.model_dump(mode="json"), "arguments": json.dumps(call.arguments)}
                for call in record.tool_calls
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
    if record.infra_error:
        st.error(f"Infra error: {record.infra_error}")
    if record.final_answer is not None:
        st.markdown("**Final answer**")
        st.code(record.final_answer, language=None)


def sidebar_filters(trials: pd.DataFrame, run_label: str) -> Filters:
    """The sidebar pickers for models, conditions and task types; everything starts picked."""

    def pick(label: str, column: str, values: list[str]) -> list[str]:
        return st.sidebar.multiselect(
            label, values, default=values, key=f"filter_{column}_{run_label}"
        )

    present = set(trials["condition"])
    return Filters(
        models=pick("Models", "model", sorted(trials["model"].unique())),
        conditions=pick("Conditions", "condition", [c for c in CONDITION_ORDER if c in present]),
        templates=pick("Task types", "template", sorted(trials["template"].unique())),
    )


# --- tabs ---------------------------------------------------------------------------------


def experiment_tab(run_dir: Path, trials: pd.DataFrame) -> None:
    """The Experiment tab: the design (conditions and renames) and the facts of this run."""
    st.subheader("The experiment")
    st.markdown(
        "Each model answers questions about the UCI Online Retail data by calling 4 tools. "
        "From interface v1 to v2, one parameter of each tool is renamed; its meaning stays "
        "the same. Each task runs under 3 conditions:"
    )
    mode = run_stress_mode(run_dir, trials)
    st.dataframe(conditions_table(mode), hide_index=True)
    if mode == "stale_schema":
        st.info(STALE_SCHEMA_NOTE)
    st.dataframe(renames_table(), hide_index=True)

    st.subheader("This run")
    st.markdown(f"`{show_path(run_dir)}`: {len(trials)} trials saved.")
    if not trials.empty:
        st.dataframe(run_facts(run_dir, trials), hide_index=True)
    st.caption(
        "Results are replayed from the saved runs in this repo; no model is called. "
        "Runs are made with scripts/run_experiment.py and graded with scripts/score_run.py."
    )


def measures_section(run_dir: Path, shown: pd.DataFrame, records: dict[str, TraceRecord]) -> None:
    """Old names, retries and format-free success (arl.experiments.analysis) for the trials
    the filters keep. Nothing if they keep none or the run has no scores yet."""
    scores = ResultsRepository(run_dir).load_scores()
    if shown.empty or not scores:
        return
    st.markdown("**Old names, retries and the answer format**")
    try:
        tasks = analysis.run_tasks(records[shown["trial_id"].iloc[0]].run_name)
    except LookupError:
        st.info(NO_CONFIG)
        return
    picked = [records[trial_id] for trial_id in shown["trial_id"]]
    st.dataframe(analysis.summarize(picked, scores, tasks), hide_index=True)
    st.caption(MEASURES_NOTE)


def results_tab(
    run_dir: Path,
    trials: pd.DataFrame,
    records: dict[str, TraceRecord],
    filters: Filters,
    dark: bool,
) -> None:
    """The Results tab: success and cost charts, the trials per model and condition, and the
    measures behind the failures."""
    scored = is_scored(trials)
    if not scored.any():
        st.info(NO_SCORES)
    else:
        if not scored.all():
            st.warning(
                f"{(~scored).sum()} trials have no score yet, so the charts leave them out. "
                "Score the run again with scripts/score_run.py."
            )
        rows = chart_rows(trials, filters)
        picked = rows[rows["model"].isin(filters.models)]
        models = chosen(filters.models, trials["model"].unique())
        templates = chosen(filters.templates, trials["template"].unique())
        figure = charts.success_chart(rows, models=models, templates=templates, dark=dark)
        show_chart(figure, "success", metrics.success_rates(picked))
        figure = charts.template_heatmap(rows, models=models, dark=dark)
        show_chart(figure, "heatmap", metrics.success_rates(picked, by=["template", "condition"]))
        # Dollars exist only for a model with a per-token price (a hosted API); a self-hosted
        # model has none, so without one the dollar choice would only draw an empty chart.
        priced = trials["cost_usd"].notna().any()
        measure = "tokens"
        if priced:
            choice = st.radio(
                "Cost measure for the last chart",
                ["tokens", "dollars"],
                horizontal=True,
                key="measure",
            )
            measure = "usd" if choice == "dollars" else "tokens"
        figure = charts.cost_scatter(
            rows,
            models=models,
            conditions=chosen(filters.conditions, trials["condition"].unique()),
            measure=measure,
            dark=dark,
        )
        numbers = metrics.cost_table(picked)
        if not priced:
            numbers = numbers.loc[:, ~numbers.columns.str.endswith("_usd")]
        show_chart(figure, "cost", numbers)

    shown = filters.apply(trials)
    st.markdown("**Trials per model and condition**")
    if shown.empty:
        st.info("No trials match the filters.")
    st.dataframe(outcome_table(shown), hide_index=True)
    measures_section(run_dir, shown, records)
    st.download_button(
        "Download these trials as CSV",
        shown.to_csv(index=False),
        file_name="trials.csv",
        mime="text/csv",
        key="download",
    )


def failures_tab(
    trials: pd.DataFrame, filters: Filters, records: dict[str, TraceRecord], dark: bool
) -> None:
    """The Failures tab: failure counts by type, then the trace explorer to open one trial."""
    labels = [label.value for label in FailureLabel]
    picked = st.multiselect("Failure types", labels, default=labels, key="failure_types")
    if is_scored(trials).any():
        rows = chart_rows(trials, filters)
        models = chosen(filters.models, trials["model"].unique())
        figure = charts.failure_chart(rows, models=models, labels=chosen(picked, labels), dark=dark)
        counts = metrics.failure_counts(rows[rows["model"].isin(filters.models)])
        show_chart(figure, "failures", counts[counts["failure_label"].isin(picked)])
    else:
        st.info(NO_SCORES)
    trials = filters.apply(trials)
    failed = trials[trials["failure_label"].isin(picked)]

    st.subheader("Trace explorer")
    scored = bool(trials["failure_label"].notna().any())
    only_failed = st.toggle(
        "Only trials with the failure types above",
        value=scored,
        disabled=not scored,
        key="only_failed",
    )
    table = failed if only_failed else trials
    if table.empty:
        st.info("No trials match the filters.")
        return
    table = table.sort_values(["model", "task_id", "condition"], key=_condition_order)
    st.dataframe(table[EXPLORER_COLUMNS], hide_index=True)
    rows = table.set_index("trial_id")
    trial_id = st.selectbox(
        "Open a trial",
        list(rows.index),
        format_func=lambda t: trial_label(rows.loc[t]),
        key="trial",
    )
    row = rows.loc[trial_id]
    render_trace(records[trial_id], row["success"], row["failure_label"])


def data_tab(dark: bool) -> None:
    """The Data tab: the cleaning report and revenue by month for the countries picked."""
    st.subheader("Cleaning")
    if CLEANING_REPORT.is_file():
        st.dataframe(pd.read_csv(CLEANING_REPORT), hide_index=True)
    else:
        st.info("scripts/clean_data.py writes results/final/cleaning_report.csv.")

    st.subheader("Revenue by month")
    if REVENUE_TABLE.is_file():  # saved by scripts/clean_data.py: no raw data needed
        sales = pd.read_csv(REVENUE_TABLE, dtype={"Month": str, "Country": str})
    elif not RAW_PATH.is_file():
        st.info("Download the data first: uv run python scripts/download_data.py")
        return
    elif st.toggle("Load the cleaned data (about 30 s the first time)", key="load_data"):
        sales = clean_sales(str(RAW_PATH))
    else:
        return
    countries = sorted(sales["Country"].dropna().unique())
    picked = st.multiselect("Countries", countries, key="countries", placeholder="All countries")
    show_chart(charts.revenue_chart(sales, countries=picked or None, dark=dark), "revenue")


def render(version: str) -> None:
    """The whole dashboard."""
    st.title("Agent Reliability Lab")
    st.caption(f"v{version} · Do LLM agents still call tools correctly after a rename?")

    runs = find_runs(RESULTS_DIR)
    label = st.sidebar.selectbox("Run", list(runs), key="run")
    run_dir = runs[label]
    trials, records = load_run(str(run_dir), run_stamp(run_dir))
    if run_dir == SAMPLE_RUN:
        st.warning(
            "This is the scripted sample run in tests/fixtures/sample_run: 30 made-up trials "
            "that cover every failure label, for testing the app. They are not results."
        )
    filters = sidebar_filters(trials, label)
    st.sidebar.caption(f"{len(filters.apply(trials))} of {len(trials)} trials")
    dark = st.context.theme.get("type") == "dark"

    experiment, results, failures, data = st.tabs(["Experiment", "Results", "Failures", "Data"])
    with experiment:
        experiment_tab(run_dir, trials)
    with results:
        results_tab(run_dir, trials, records, filters, dark)
    with failures:
        failures_tab(trials, filters, records, dark)
    with data:
        data_tab(dark)
