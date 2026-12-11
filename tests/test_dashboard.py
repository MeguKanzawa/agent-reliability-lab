"""Tests for the dashboard (app.py and arl.dashboard.views), on the scripted sample run.

The app tests use Streamlit's AppTest, which runs app.py headless in this process, so the
module attributes patched here are the ones the app sees. No test calls a real model.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from arl.dashboard import charts, views
from arl.data.loader import PROJECT_ROOT
from arl.models.fake import FakeAdapter, call, say
from arl.storage.repository import ResultsRepository
from arl.storage.schema import TraceRecord

APP = str(PROJECT_ROOT / "app.py")
SAMPLE_RETAIL = PROJECT_ROOT / "tests" / "fixtures" / "retail_sample.csv"


def sample_trials() -> pd.DataFrame:
    frame, _ = views.load_run(str(views.SAMPLE_RUN), views.run_stamp(views.SAMPLE_RUN))
    return frame


# --- tables and helpers -------------------------------------------------------------------


def test_find_runs_lists_final_first_and_the_sample_last(tmp_path):
    results = tmp_path / "results"
    record = TraceRecord.from_json_line(
        (views.SAMPLE_RUN / "qwen3.5-4b.jsonl").read_text().splitlines()[0]
    )
    for folder in ("scratch/pilot", "final"):
        ResultsRepository(results / folder).append(record)
    (results / "scored_only").mkdir()
    (results / "scored_only" / "scores.jsonl").write_text("")
    runs = views.find_runs(results)
    assert list(runs) == ["results/final", "results/scratch/pilot", views.SAMPLE_LABEL]
    assert views.find_runs(tmp_path / "none") == {views.SAMPLE_LABEL: views.SAMPLE_RUN}


def test_run_stamp_changes_when_a_trial_is_added(tmp_path):
    record = TraceRecord.from_json_line(
        (views.SAMPLE_RUN / "qwen3.5-4b.jsonl").read_text().splitlines()[0]
    )
    repository = ResultsRepository(tmp_path)
    repository.append(record)
    before = views.run_stamp(tmp_path)
    repository.append(record.model_copy(update={"trial_id": "another"}))
    assert views.run_stamp(tmp_path) != before


def test_filters_keep_only_the_chosen_rows():
    trials = sample_trials()
    filters = views.Filters(["qwen3.5-4b"], ["stress"], ["invoice_total", "product_units"])
    kept = filters.apply(trials)
    assert len(kept) == 2
    assert set(kept["model"]) == {"qwen3.5-4b"} and set(kept["condition"]) == {"stress"}


def test_conditions_table_comes_from_the_perturbation_engine():
    table = views.conditions_table().set_index("condition")
    assert table.loc["BASELINE", "tool schemas shown"] == "v1"
    assert table.loc["STRESS", "arguments accepted"] == "v2"
    assert table.loc["RECOVERY", "retries after a rejected call"] == 1
    stale_schema = views.conditions_table("stale_schema").set_index("condition")
    assert stale_schema.loc["STRESS", "tool schemas shown"] == "v1"


def test_renames_table_lists_one_rename_per_tool():
    table = views.renames_table()
    assert len(table) == 4
    assert table.set_index("tool").loc["get_top_products", "v2 parameter"] == "limit"


def test_outcome_table_counts_the_sample_run():
    table = views.outcome_table(sample_trials())
    assert len(table) == 6
    assert list(table["condition"][:3]) == ["baseline", "stress", "recovery"]
    assert table["trials"].sum() == 30
    assert table["succeeded"].sum() == 16
    assert table["INFRA or unscored"].sum() == 2
    assert (table["succeeded"] + table["failed"] + table["INFRA or unscored"]).equals(
        table["trials"]
    )


def test_run_facts_without_metadata():
    facts = views.run_facts(views.SAMPLE_RUN, sample_trials())
    assert list(facts["model"]) == ["gpt-6-luna", "qwen3.5-4b"]
    assert list(facts["trials"]) == [15, 15]
    assert set(facts["model id"]) == {"-"}


@pytest.mark.parametrize(
    ("success", "label", "text"),
    [(True, None, "success"), (False, "MISREAD", "MISREAD"), (pd.NA, "INFRA", "INFRA"),
     (pd.NA, None, "not scored"), (False, None, "failed")],
)  # fmt: skip
def test_outcome_text(success, label, text):
    assert views.outcome_text(success, label) == text


def test_pretty_json_and_paths(tmp_path):
    assert views.pretty_json('{"a": 1}') == '{\n  "a": 1\n}'
    assert views.pretty_json("not json") == "not json"
    assert views.pretty_json(None) == "None"
    assert views.show_path(views.SAMPLE_RUN) == "tests/fixtures/sample_run"
    assert views.show_path(tmp_path) == str(tmp_path)


# --- the app ------------------------------------------------------------------------------


@pytest.fixture
def app(monkeypatch, tmp_path):
    """The app on the sample run only, with no raw data file."""
    monkeypatch.setattr(views, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(views, "RAW_PATH", tmp_path / "no_data.xlsx")
    return AppTest.from_file(APP, default_timeout=60)


def test_the_app_opens_the_sample_run_with_a_warning(app):
    app.run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Experiment", "Results", "Failures", "Data"]
    assert "not results" in app.warning[0].value
    assert app.sidebar.caption[0].value == "30 of 30 trials"


def test_an_unscored_run_and_filters_that_keep_nothing(app, tmp_path):
    record = TraceRecord.from_json_line(
        (views.SAMPLE_RUN / "qwen3.5-4b.jsonl").read_text().splitlines()[0]
    )
    ResultsRepository(tmp_path / "results" / "final").append(record)
    app.run()
    assert app.sidebar.selectbox(key="run").value == "results/final"
    assert not app.warning
    assert any("no scores yet" in info.value for info in app.info)
    assert app.toggle(key="only_failed").value is False  # no labels to filter on
    assert app.selectbox(key="trial").value == record.trial_id

    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("qwen3.5-4b").run()
    assert not app.exception
    assert app.sidebar.caption[0].value == "0 of 1 trials"
    assert "No trials match the filters." in [info.value for info in app.tabs[2].info]
    assert "No trials match the filters." in [info.value for info in app.tabs[1].info]


def test_charts_not_written_yet_show_a_note(app):
    app.run()
    notes = " ".join(info.value for info in app.info)
    for name in ("success_by_condition", "success_heatmap", "cost_vs_success"):
        assert f"charts.{name}" in notes
    assert "charts.failure_distribution" in notes
    assert "Download the data first" in notes


def test_the_charts_get_the_filtered_trials(app, monkeypatch):
    seen: dict[str, object] = {}

    def draw(name):
        def chart(rows, *args):
            seen[name] = (len(rows), args)
            return go.Figure()

        return chart

    for name in ("success_by_condition", "failure_distribution", "cost_vs_success"):
        monkeypatch.setattr(charts, name, draw(name))
    app.run()
    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("gpt-6-luna").run()
    app.radio(key="measure").set_value("dollars").run()
    assert not app.exception
    assert seen["success_by_condition"] == (15, ())
    assert seen["cost_vs_success"] == (15, ("dollars",))
    trials = sample_trials()
    qwen_labelled = trials[(trials["model"] == "qwen3.5-4b") & trials["failure_label"].notna()]
    assert seen["failure_distribution"][0] == len(qwen_labelled) == 11  # INFRA included
    assert len(app.get("plotly_chart")) == 3


def test_the_trace_explorer_opens_a_trial(app):
    app.run()
    trial = "sample:qwen3.5-4b:sample-invoice_total:stress:r0"
    app.selectbox(key="trial").set_value(trial).run()
    assert not app.exception
    failures = app.tabs[2]
    metrics = {m.label: m.value for m in failures.metric}
    assert metrics["Outcome"] == "INVALID_ARGS"
    assert metrics["Stop reason"] == "invalid_call"
    assert any("invoice_no" in code.value for code in failures.code)
    assert any(trial in caption.value for caption in failures.caption)


def test_the_explorer_can_show_every_trial(app):
    app.run()
    shown = len(app.selectbox(key="trial").options)
    app.toggle(key="only_failed").set_value(False).run()
    assert len(app.selectbox(key="trial").options) == 30 > shown


def test_filtering_out_the_open_trial_keeps_the_app_working(app):
    app.run()
    app.selectbox(key="trial").set_value("sample:gpt-6-luna:sample-invoice_customer:stress:r0")
    app.run()
    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("gpt-6-luna").run()
    assert not app.exception
    assert app.selectbox(key="trial").value.startswith("sample:qwen3.5-4b:")


def test_run_one_task_live(app, monkeypatch):
    fake = FakeAdapter([call("get_invoice", invoice_no="559790"), say("ANSWER: 326.40")])
    monkeypatch.setattr(views, "build_adapter", lambda name, settings: fake)
    app.run()
    assert app.selectbox(key="live_config").value == "sample"
    app.button(key="live_run").click().run()
    assert not app.exception
    experiment = app.tabs[0]
    metrics = {m.label: m.value for m in experiment.metric}
    assert metrics["Stop reason"] == "answered"
    assert metrics["Model calls"] == "2"
    assert any("326.4" in code.value for code in experiment.code)  # the reference answer


def test_a_failed_live_run_shows_the_error(app, monkeypatch):
    def missing(name, settings):
        raise RuntimeError("arl.models.openai_adapter does not exist yet")

    monkeypatch.setattr(views, "build_adapter", missing)
    app.run()
    app.selectbox(key="live_model").set_value("gpt-6-luna").run()
    app.button(key="live_run").click().run()
    assert "does not exist yet" in app.tabs[0].error[0].value


def test_live_needs_the_config_tasks_file(app):
    app.run()
    app.selectbox(key="live_config").set_value("full").run()
    assert any("does not exist yet" in info.value for info in app.tabs[0].info)


def test_the_data_tab_loads_the_cleaned_data_on_request(app, monkeypatch, tmp_path):
    monkeypatch.setattr(views, "RAW_PATH", SAMPLE_RETAIL)
    monkeypatch.setattr(views, "CLEANING_REPORT", tmp_path / "missing.csv")
    app.run()
    data = app.tabs[3]
    assert "clean_data.py" in data.info[0].value
    app.toggle(key="load_data").set_value(True).run()
    assert not app.exception
    countries = app.multiselect(key="countries")
    assert "United Kingdom" in countries.options
    countries.select("France").run()
    assert any("charts.revenue_by_month" in info.value for info in app.tabs[3].info)
