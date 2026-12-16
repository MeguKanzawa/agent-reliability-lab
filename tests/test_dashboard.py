"""Tests for the dashboard (app.py and arl.dashboard.views), on the scripted sample run.

The app tests use Streamlit's AppTest, which runs app.py headless in this process, so the
module attributes patched here are the ones the app sees. No test calls a real model.
"""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from arl.dashboard import charts, views
from arl.data.loader import PROJECT_ROOT
from arl.evaluation import metrics
from arl.evaluation.labels import FailureLabel
from arl.storage.repository import ResultsRepository
from arl.storage.schema import TraceRecord

APP = str(PROJECT_ROOT / "app.py")
SAMPLE_RETAIL = PROJECT_ROOT / "tests" / "fixtures" / "retail_sample.csv"
CHART_TITLES = [
    "Success rate by condition",
    "Success rate by task type",
    "Success against cost per trial",
    "Failures by condition",
]


def sample_trials() -> pd.DataFrame:
    frame, _ = views.load_run(str(views.SAMPLE_RUN), views.run_stamp(views.SAMPLE_RUN))
    return frame


def figures(app: AppTest) -> list[dict]:
    """Every chart the app drew, as Plotly figure JSON, in page order."""
    return [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]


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


def test_chart_rows_match_the_metrics_trials_frame():
    """The charts get the same numbers from the app as from metrics.load_run()."""
    trials = sample_trials()
    everything = views.Filters(
        sorted(trials["model"].unique()), views.CONDITION_ORDER, sorted(trials["template"].unique())
    )
    ours = views.chart_rows(trials, everything).sort_values("trial_id", ignore_index=True)
    theirs = metrics.load_run(views.SAMPLE_RUN, PROJECT_ROOT / "configs")
    theirs = theirs.sort_values("trial_id", ignore_index=True)
    columns = ["trial_id", "model", "condition", "template", "success", "failure_label"]
    columns += ["infra", "tokens", "latency_s", "cost_usd", "retries_used"]
    pd.testing.assert_frame_equal(ours[columns], theirs[columns])


def test_chart_rows_drop_unscored_trials_and_apply_every_filter_but_the_model_one():
    trials = sample_trials()
    unscored = trials.index[:4]
    trials.loc[unscored, "success"] = pd.NA
    trials.loc[unscored, "failure_label"] = None
    filters = views.Filters(["qwen3.5-4b"], ["stress"], sorted(trials["template"].unique()))
    rows = views.chart_rows(trials, filters)
    expected = trials[(trials["condition"] == "stress") & ~trials.index.isin(unscored)]
    assert sorted(rows["trial_id"]) == sorted(expected["trial_id"])
    assert set(rows["model"]) == {"llama3.2-3b", "qwen3.5-4b"}  # the charts filter models


def test_conditions_table_comes_from_the_perturbation_engine():
    table = views.conditions_table().set_index("condition")
    assert table.loc["BASELINE", "tool schemas shown"] == "v1"
    assert table.loc["STRESS", "arguments accepted"] == "v2"
    assert table.loc["RECOVERY", "retries after a rejected call"] == 1
    stale_schema = views.conditions_table("stale_schema").set_index("condition")
    assert stale_schema.loc["STRESS", "tool schemas shown"] == "v1"


def test_the_stress_mode_comes_from_the_run_metadata(tmp_path):
    trials = sample_trials()
    assert views.run_stress_mode(tmp_path, trials) == "stale_docs"  # no metadata: the default
    repository = ResultsRepository(tmp_path)
    repository.write_meta("llama3.2-3b", {"config": {"stress_mode": "stale_docs"}})
    assert views.run_stress_mode(tmp_path, trials) == "stale_docs"
    repository.write_meta("qwen3.5-4b", {"config": {"stress_mode": "stale_schema"}})
    assert views.run_stress_mode(tmp_path, trials) == "stale_schema"
    assert views.run_stress_mode(tmp_path, pd.DataFrame()) == "stale_docs"  # an empty run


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
    assert list(facts["model"]) == ["llama3.2-3b", "qwen3.5-4b"]
    assert list(facts["trials"]) == [15, 15]
    assert set(facts["model id"]) == {"-"}


@pytest.mark.parametrize(
    ("success", "label", "text"),
    [(True, None, "success"), (False, "MISREAD", "MISREAD"), (pd.NA, None, "not scored")],
)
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
    """The app on the sample run only, with no raw data file and no revenue table."""
    monkeypatch.setattr(views, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(views, "RAW_PATH", tmp_path / "no_data.xlsx")
    monkeypatch.setattr(views, "REVENUE_TABLE", tmp_path / "no_revenue.csv")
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
    assert measures(app) is None  # no scores, so no measures
    assert app.selectbox(key="trial").value == record.trial_id
    assert not app.get("plotly_chart")  # no scores, so no charts

    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("qwen3.5-4b").run()
    assert not app.exception
    assert app.sidebar.caption[0].value == "0 of 1 trials"
    assert "No trials match the filters." in [info.value for info in app.tabs[2].info]
    assert "No trials match the filters." in [info.value for info in app.tabs[1].info]


def test_the_experiment_tab_shows_the_run_stress_mode(app, tmp_path):
    final = tmp_path / "results" / "final"
    shutil.copytree(views.SAMPLE_RUN, final)
    ResultsRepository(final).write_meta("qwen3.5-4b", {"config": {"stress_mode": "stale_schema"}})
    app.run()
    assert not app.exception
    table = app.tabs[0].dataframe[0].value.set_index("condition")
    assert list(table["tool schemas shown"]) == ["v1", "v1", "v1"]
    assert list(table["arguments accepted"]) == ["v1", "v2", "v2"]
    assert app.tabs[0].info[0].value == views.STALE_SCHEMA_NOTE
    app.sidebar.selectbox(key="run").set_value(views.SAMPLE_LABEL).run()  # the default mode
    table = app.tabs[0].dataframe[0].value.set_index("condition")
    assert list(table["tool schemas shown"]) == ["v1", "v2", "v2"]
    assert not app.tabs[0].info


def measures(app: AppTest) -> pd.DataFrame | None:
    """The Results tab's table of old names, retries and format-free success, if drawn."""
    tables = [frame.value for frame in app.tabs[1].dataframe]
    return next((table for table in tables if "old-name trials" in table.columns), None)


def test_the_results_tab_shows_old_names_retries_and_format(app):
    app.run()  # the sample run
    assert not app.exception
    table = measures(app).set_index(["model", "condition"])
    assert table.loc[("llama3.2-3b", "recovery"), "old name fixed"] == "2 of 2"
    assert table.loc[("qwen3.5-4b", "stress"), "old-name trials"] == 3
    assert views.MEASURES_NOTE in [caption.value for caption in app.tabs[1].caption]
    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("qwen3.5-4b").run()  # the filters apply to the table too
    assert set(measures(app)["model"]) == {"llama3.2-3b"}


def test_no_measures_without_the_run_config(app, tmp_path):
    final = tmp_path / "results" / "final"
    for record in ResultsRepository(views.SAMPLE_RUN).load_traces():
        ResultsRepository(final).append(record.model_copy(update={"run_name": "nameless"}))
    shutil.copy(views.SAMPLE_RUN / "scores.jsonl", final)
    app.run()
    assert not app.exception
    assert measures(app) is None
    assert views.NO_CONFIG in [info.value for info in app.tabs[1].info]


def test_the_app_draws_the_four_charts_with_their_numbers(app):
    app.run()
    assert not app.exception
    assert [figure["layout"]["title"]["text"] for figure in figures(app)] == CHART_TITLES
    numbers = [e for e in app.expander if e.label == "Numbers behind this chart"]
    assert len(numbers) == 4
    assert "Download the data first" in " ".join(info.value for info in app.info)


def test_the_charts_get_the_filters(app, monkeypatch):
    seen: dict[str, tuple] = {}

    def spy(name):
        real = getattr(charts, name)

        def chart(rows, **options):
            seen[name] = (len(rows), options)
            return real(rows, **options)

        return chart

    for name in ("success_chart", "template_heatmap", "cost_scatter", "failure_chart"):
        monkeypatch.setattr(charts, name, spy(name))
    app.run()
    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("llama3.2-3b").run()
    app.multiselect(key="failure_types").unselect("INFRA").run()
    assert not app.exception
    qwen = {"models": ["qwen3.5-4b"], "dark": False}
    assert seen["success_chart"] == (30, {**qwen, "templates": None})
    assert seen["template_heatmap"] == (30, qwen)
    assert seen["cost_scatter"] == (30, {**qwen, "conditions": None, "measure": "tokens"})
    labels = [label.value for label in FailureLabel if label is not FailureLabel.INFRA]
    assert seen["failure_chart"] == (30, {**qwen, "labels": labels})
    success = figures(app)[0]
    assert [bars["name"] for bars in success["data"]] == ["qwen3.5-4b"]
    assert success["data"][0]["marker"]["color"] == charts.LIGHT["series"][1]  # its own color


def test_no_dollar_choice_when_no_model_has_a_price(app):
    app.run()  # the sample run: both models are self-hosted
    assert "measure" not in [radio.key for radio in app.radio]
    columns = [column for frame in app.dataframe for column in frame.value.columns]
    assert "mean_tokens" in columns
    assert not [column for column in columns if column.endswith("_usd")]


def test_the_dollar_choice_appears_when_a_model_has_a_price(app, tmp_path, monkeypatch):
    final = tmp_path / "results" / "final"
    for record in ResultsRepository(views.SAMPLE_RUN).load_traces():
        if record.model == "qwen3.5-4b":  # priced, as a hosted model would be
            record = record.model_copy(update={"cost_usd": 0.002})
        ResultsRepository(final).append(record)
    shutil.copy(views.SAMPLE_RUN / "scores.jsonl", final)
    measures: list[str] = []
    real = charts.cost_scatter

    def cost_scatter(rows, **options):
        measures.append(options["measure"])
        return real(rows, **options)

    monkeypatch.setattr(charts, "cost_scatter", cost_scatter)
    app.run()
    app.radio(key="measure").set_value("dollars").run()
    assert not app.exception
    assert measures == ["tokens", "usd"]
    columns = [column for frame in app.dataframe for column in frame.value.columns]
    assert "total_cost_usd" in columns
    app.toggle(key="only_failed").set_value(False).run()  # list every trial, not only failures
    app.selectbox(key="trial").set_value("sample:qwen3.5-4b:sample-invoice_total:baseline:r0").run()
    assert "0.00200 USD" in " ".join(caption.value for caption in app.caption)  # the trace's cost


def test_trials_without_a_score_are_left_out_of_the_charts(app, tmp_path):
    run = tmp_path / "results" / "final"
    for line in (views.SAMPLE_RUN / "qwen3.5-4b.jsonl").read_text().splitlines():
        ResultsRepository(run).append(TraceRecord.from_json_line(line))
    scores = (views.SAMPLE_RUN / "scores.jsonl").read_text().splitlines()
    qwen = [line for line in scores if ":qwen3.5-4b:" in line]
    (run / "scores.jsonl").write_text("\n".join(qwen[:-3]) + "\n")
    app.run()
    assert not app.exception
    assert app.warning[0].value.startswith("3 trials have no score yet")
    assert len(figures(app)) == 4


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
    app.selectbox(key="trial").set_value("sample:llama3.2-3b:sample-invoice_customer:stress:r0")
    app.run()
    models = next(m for m in app.sidebar.multiselect if m.label == "Models")
    models.unselect("llama3.2-3b").run()
    assert not app.exception
    assert app.selectbox(key="trial").value.startswith("sample:qwen3.5-4b:")


def test_the_dashboard_only_replays_saved_runs(app):
    app.run()
    experiment = app.tabs[0]
    assert any("no model is called" in caption.value for caption in experiment.caption)
    assert not app.button  # no "Run LIVE" button: nothing on the page calls a model


def test_the_data_tab_loads_the_cleaned_data_on_request(app, monkeypatch, tmp_path):
    monkeypatch.setattr(views, "RAW_PATH", SAMPLE_RETAIL)
    monkeypatch.setattr(views, "CLEANING_REPORT", tmp_path / "missing.csv")
    app.run()
    data = app.tabs[3]
    assert "clean_data.py" in data.info[0].value
    app.toggle(key="load_data").set_value(True).run()
    assert not app.exception
    countries = app.multiselect(key="countries")
    assert countries.options == ["United Kingdom", "Unspecified"]
    countries.select("Unspecified").run()
    assert not app.exception
    revenue = figures(app)[-1]
    assert revenue["layout"]["title"]["text"] == "Revenue by month"
    assert revenue["layout"]["title"]["subtitle"]["text"].startswith("Countries: Unspecified")


def test_the_data_tab_reads_the_saved_revenue_table(app, monkeypatch):
    saved = PROJECT_ROOT / "results" / "final" / "revenue_by_month.csv"
    monkeypatch.setattr(views, "REVENUE_TABLE", saved)
    app.run()  # RAW_PATH is missing: the table alone is enough
    assert not app.exception
    assert "United Kingdom" in app.multiselect(key="countries").options
    assert figures(app)[-1]["layout"]["title"]["text"] == "Revenue by month"
