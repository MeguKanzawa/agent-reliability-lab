"""Tests for arl.dashboard.charts: each chart draws the right numbers, applies its filters,
keeps each model's color under filtering, and degrades to a message on an empty selection."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
from factories import make_trace

from arl.dashboard import charts
from arl.data.loader import load_raw
from arl.data.processor import clean
from arl.data.tasks import load_tasks
from arl.evaluation import metrics
from arl.evaluation.classifier import score_trial
from arl.evaluation.scoring import write_scores

FIXTURES = Path(__file__).parent / "fixtures"
LLAMA, QWEN = "llama3.2-3b", "qwen3.5-4b"


def trial(model, condition, template, success, label=None, tokens=100, cost=0.01):
    infra = label == "INFRA"
    return {
        "trial_id": f"{model}:{condition}:{template}:{len(ROWS)}",
        "model": model,
        "condition": condition,
        "template": template,
        "task_id": f"{template}-{len(ROWS) % 2}",
        "success": None if infra else success,
        "failure_label": label if (label or success is False) else None,
        "infra": infra,
        "tokens": tokens,
        "latency_s": 1.0,
        "cost_usd": cost,
        "retries_used": 0,
    }


ROWS: list[dict] = []
# Made-up rows. LLAMA gets a dollar cost (the real one has none) so the USD path is tested.
for model, cost in ((LLAMA, 0.01), (QWEN, None)):
    for template in ("invoice_total", "top_products"):
        ROWS.append(trial(model, "baseline", template, True, cost=cost))
        ROWS.append(trial(model, "baseline", template, True, cost=cost))
        ROWS.append(trial(model, "stress", template, False, "INVALID_ARGS", cost=cost))
        ROWS.append(trial(model, "stress", template, True, tokens=120, cost=cost))
        ROWS.append(trial(model, "recovery", template, True, tokens=300, cost=cost))
        ROWS.append(trial(model, "recovery", template, False, "MISREAD", tokens=300, cost=cost))
ROWS.append(trial(QWEN, "stress", "invoice_total", None, "INFRA", cost=None))
DF = pd.DataFrame(ROWS).astype({"success": "boolean", "cost_usd": "float64"})


def bars(fig: go.Figure, name: str) -> go.Bar:
    return next(t for t in fig.data if t.name == name)


# --- colors -------------------------------------------------------------------------------


def test_known_models_take_the_first_two_slots():
    colors = charts.model_colors([QWEN, "zeta", LLAMA])
    assert colors == {LLAMA: "#257de0", QWEN: "#f47230", "zeta": "#00b894"}


def test_a_known_model_keeps_its_slot_when_the_other_is_missing():
    # e.g. a run with Qwen and an older model name: Qwen stays orange, the other takes slot 3
    colors = charts.model_colors([QWEN, "gpt-6-luna"])
    assert colors == {QWEN: "#f47230", "gpt-6-luna": "#00b894"}
    assert charts.model_colors([f"m{i}" for i in range(5)])["m4"] == charts.LIGHT["series"][6]


def test_dark_mode_uses_the_dark_steps():
    assert charts.model_colors([LLAMA], dark=True)[LLAMA] == "#338ced"


def test_too_many_models_for_the_palette_raise():
    with pytest.raises(ValueError, match="distinct colors"):
        charts.model_colors([f"m{i}" for i in range(8)])


def test_filtering_never_repaints_a_model():
    full = charts.success_chart(DF)
    only_qwen = charts.success_chart(DF, models=[QWEN])
    assert bars(only_qwen, QWEN).marker.color == bars(full, QWEN).marker.color == "#f47230"


# --- 1. success chart ---------------------------------------------------------------------


def test_success_chart_draws_rates_and_ci_from_metrics():
    fig = charts.success_chart(DF)
    llama = bars(fig, LLAMA)
    assert list(llama.x) == ["Baseline", "Stress", "Recovery"]
    assert list(llama.y) == [1.0, 0.5, 0.5]
    low, high = metrics.wilson_interval(2, 4)
    assert llama.error_y.arrayminus[1] == pytest.approx(0.5 - low)
    assert llama.error_y.array[1] == pytest.approx(high - 0.5)


def test_success_chart_excludes_infra_from_the_rate():
    qwen = bars(charts.success_chart(DF), QWEN)
    assert qwen.y[1] == 0.5  # 2 of 4 scored; the INFRA trial is not counted
    assert qwen.customdata[1][4] == 1  # but it is reported in the hover


def test_success_chart_filters_by_template():
    fig = charts.success_chart(DF, templates=["top_products"])
    assert "top_products" in fig.layout.title.subtitle.text
    assert list(bars(fig, QWEN).y) == [1.0, 0.5, 0.5]


def test_success_chart_on_an_empty_selection_shows_a_message():
    fig = charts.success_chart(DF, models=[])
    assert fig.data == ()
    assert fig.layout.title.subtitle.text == "No trials match these filters"


# --- 2. failure chart ---------------------------------------------------------------------


def test_failure_chart_stacks_counts_in_fixed_label_order():
    fig = charts.failure_chart(DF)
    assert [t.name for t in fig.data] == [
        "Invalid arguments",
        "Misread result",
        "Infra error (not scored)",
    ]
    assert fig.layout.barmode == "stack"
    invalid = bars(fig, "Invalid arguments")
    assert list(invalid.y) == [0, 2, 0, 0, 2, 0]  # llama b/s/r, then qwen b/s/r


def test_failure_chart_with_one_model_uses_a_plain_condition_axis():
    fig = charts.failure_chart(DF, models=[LLAMA])
    assert list(bars(fig, "Misread result").x) == ["Baseline", "Stress", "Recovery"]
    assert list(bars(fig, "Misread result").y) == [0, 0, 2]


def test_failure_chart_colors_infra_gray():
    infra = bars(charts.failure_chart(DF), "Infra error (not scored)")
    assert infra.marker.color == charts.LIGHT["axis"]


def test_failure_chart_filters_by_label_and_handles_nothing_left():
    fig = charts.failure_chart(DF, labels=["MISREAD"])
    assert [t.name for t in fig.data] == ["Misread result"]
    empty = charts.failure_chart(DF, labels=["WRONG_TOOL"])
    assert empty.layout.title.subtitle.text == "No failures match these filters"
    assert charts.failure_chart(DF, models=[]).data == ()


# --- 3. heatmap ---------------------------------------------------------------------------


def test_heatmap_puts_templates_in_rows_and_conditions_in_columns():
    heat = charts.template_heatmap(DF, models=[LLAMA]).data[0]
    assert list(heat.x) == ["Baseline", "Stress", "Recovery"]
    assert list(heat.y)[:2] == ["Invoice total", "Product units"]
    z = pd.DataFrame(heat.z, index=heat.y, columns=heat.x)
    assert z.loc["Invoice total"].tolist() == [1.0, 0.5, 0.5]
    assert math.isnan(z.loc["Product units", "Baseline"])  # no trials for that template
    assert (heat.zmin, heat.zmax) == (0, 1)


def test_heatmap_labels_every_cell_and_marks_empty_ones():
    fig = charts.template_heatmap(DF, models=[LLAMA])
    texts = [a.text for a in fig.layout.annotations]
    assert len(texts) == 5 * 3
    assert texts.count("–") == 3 * 3  # 3 templates without trials
    assert texts[:3] == ["100%", "50%", "50%"]


def test_heatmap_text_contrasts_with_its_cell():
    fig = charts.template_heatmap(DF, models=[LLAMA])
    full, half = fig.layout.annotations[0], fig.layout.annotations[1]
    assert full.font.color == "#ffffff"  # 100%: darkest blue
    dark = charts.template_heatmap(DF, models=[LLAMA], dark=True)
    assert dark.layout.annotations[0].font.color == "#191919"  # 100%: lightest in dark mode
    assert half.font.color == "#ffffff"


def test_heatmap_on_an_empty_selection_shows_a_message():
    assert charts.template_heatmap(DF, models=[]).data == ()


# --- 4. cost scatter ----------------------------------------------------------------------


def test_cost_scatter_places_points_by_tokens_and_rate():
    fig = charts.cost_scatter(DF)
    llama = next(t for t in fig.data if t.name == LLAMA)
    assert list(llama.text) == ["Baseline", "Stress", "Recovery"]
    assert list(llama.x) == [100, 110, 300]
    assert list(llama.y) == [1.0, 0.5, 0.5]
    assert list(llama.marker.symbol) == ["circle", "square", "diamond"]
    # The x axis leaves room for the label right of the furthest point.
    assert fig.layout.xaxis.range[1] > max(max(t.x) for t in fig.data)


def test_cost_scatter_in_dollars_drops_models_without_a_price():
    fig = charts.cost_scatter(DF, measure="usd")
    assert [t.name for t in fig.data] == [LLAMA]
    assert list(fig.data[0].x) == pytest.approx([0.01, 0.01, 0.01])
    only_qwen = charts.cost_scatter(DF, models=[QWEN], measure="usd")
    assert only_qwen.layout.title.subtitle.text == "No model in this selection has a dollar price"


def test_cost_scatter_filters_conditions():
    fig = charts.cost_scatter(DF, conditions=["stress"])
    assert all(list(t.text) == ["Stress"] for t in fig.data)
    assert charts.cost_scatter(DF, conditions=[]).data == ()


def test_cost_scatter_rejects_bad_measure_and_too_many_models():
    with pytest.raises(ValueError, match="measure"):
        charts.cost_scatter(DF, measure="minutes")
    crowded = pd.concat([DF.assign(model=m) for m in ("a", "b", "c", "d")], ignore_index=True)
    with pytest.raises(ValueError, match="at most 3"):
        charts.cost_scatter(crowded)


def test_cost_scatter_with_only_infra_trials_shows_a_message():
    infra_only = DF[DF["infra"]]
    fig = charts.cost_scatter(infra_only)
    assert fig.layout.title.subtitle.text == "No scored trials match these filters"


# --- 5. revenue ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def retail():
    return clean(load_raw(FIXTURES / "retail_sample.csv"))[0]


def test_revenue_by_month_sums_per_month_and_country(retail):
    table = charts.revenue_by_month(retail)
    assert list(table.columns) == ["Month", "Country", "Revenue"]
    assert table["Revenue"].sum() == pytest.approx(retail["Revenue"].sum())


def test_revenue_chart_reads_both_the_clean_data_and_the_summary(retail):
    a = charts.revenue_chart(retail)
    b = charts.revenue_chart(charts.revenue_by_month(retail))
    assert list(a.data[0].x) == list(b.data[0].x)
    assert list(a.data[0].y) == pytest.approx(list(b.data[0].y))


def test_revenue_chart_filters_countries(retail):
    fig = charts.revenue_chart(retail, countries=["United Kingdom"])
    uk = retail[retail["Country"] == "United Kingdom"]
    assert sum(fig.data[0].y) == pytest.approx(uk["Revenue"].sum())
    assert "United Kingdom" in fig.layout.title.subtitle.text
    assert charts.revenue_chart(retail, countries=["Atlantis"]).data == ()


def test_revenue_chart_marks_the_partial_month():
    table = pd.DataFrame(
        {"Month": ["2011-11", "2011-12"], "Country": ["France"] * 2, "Revenue": [10.0, 3.0]}
    )
    fig = charts.revenue_chart(table)
    assert [a.text for a in fig.layout.annotations] == ["partial month"]
    assert fig.layout.annotations[0].x == "2011-12"


def test_month_labels_show_the_year_only_where_it_changes():
    months = ["2010-12", "2011-01", "2011-02"]
    assert charts.month_labels(months) == ["Dec<br>2010", "Jan<br>2011", "Feb"]
    fig = charts.revenue_chart(pd.DataFrame({"Month": months, "Country": "UK", "Revenue": 1.0}))
    assert list(fig.layout.xaxis.tickvals) == months
    assert list(fig.data[0].x) == months


def test_committed_revenue_summary_covers_every_month():
    table = pd.read_csv(Path(__file__).parents[1] / "results" / "final" / "revenue_by_month.csv")
    assert table["Month"].nunique() == 13
    assert charts.revenue_chart(table).data[0].y[-1] > 0


# --- style and loading --------------------------------------------------------------------


def test_every_chart_uses_the_surface_and_system_font():
    for fig in (charts.success_chart(DF), charts.cost_scatter(DF, dark=True)):
        assert fig.layout.font.family.startswith("system-ui")
    assert charts.success_chart(DF).layout.paper_bgcolor == "#ffffff"
    assert charts.cost_scatter(DF, dark=True).layout.paper_bgcolor == "#191919"


def test_load_run_builds_the_trials_frame(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "pilot.toml").write_text('name = "pilot"\ntasks_file = "tasks.jsonl"\n')
    (tmp_path / "tasks.jsonl").write_text((FIXTURES / "tasks_sample.jsonl").read_text())
    task = load_tasks(FIXTURES / "tasks_sample.jsonl")[0]
    trace = make_trace(task.task_id, final_answer="ANSWER: 326.40")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "llama3.2-3b.jsonl").write_text(trace.to_json_line() + "\n")
    write_scores([score_trial(trace, task)], run_dir)

    frame = metrics.load_run(run_dir, configs)
    assert frame["success"].tolist() == [True]
    assert charts.success_chart(frame).data[0].y[0] == 1.0


def test_load_run_rejects_a_folder_with_two_runs(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    traces = [make_trace("t", run="pilot"), make_trace("t", run="full")]
    (run_dir / "m.jsonl").write_text("".join(t.to_json_line() + "\n" for t in traces))
    with pytest.raises(ValueError, match="one run"):
        metrics.load_run(run_dir, tmp_path)
