"""The dashboard's charts: pure functions from a DataFrame and filters to a Plotly figure.

Charts 1-4 take the trials frame from arl.evaluation.metrics.trials_frame() (one row per trial);
the revenue chart takes the clean retail data or the revenue_by_month() summary. Each function
filters, computes with arl.evaluation.metrics, and draws; it never reads files or calls
Streamlit, so the app (Person B) decides where data comes from and how filters are shown.

    1. success_chart     success rate by model x condition, with Wilson 95% CI whiskers
    2. failure_chart     failure labels by condition, stacked counts
    3. template_heatmap  success rate by task template x condition
    4. cost_scatter      success rate against mean tokens (or dollars) per trial
    5. revenue_chart     revenue by month, for the Data tab

Colors are the validated default palette of the data-viz guidelines. A model keeps its color
whatever the filters (color follows the entity, never its rank), the failure labels keep a
fixed order, and the heatmap uses one sequential blue. Pass dark=True for the dark-mode steps,
and show the figure with st.plotly_chart(fig, theme=None) so Streamlit keeps these colors.
Several light-mode hues sit below 3:1 contrast on white, so the app should show each chart's
numbers as a table too (the metrics functions return exactly those tables).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import pandas as pd
import plotly.graph_objects as go

from arl.data.task_builder import LAST_FULL_MONTH
from arl.data.tasks import TEMPLATES
from arl.evaluation import metrics
from arl.evaluation.labels import FailureLabel
from arl.storage.schema import Condition

# --- palette (validated: scripts/validate_palette.js, light and dark) ---------------------

LIGHT = {
    "surface": "#ffffff",
    "text": "#191919",
    "text_secondary": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"],
    "sequential": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
}
DARK = {
    "surface": "#191919",
    "text": "#efefef",
    "text_secondary": "#9c9c9c",
    "grid": "#303030",
    "axis": "#474747",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"],
    # Low values recede toward the dark surface, so the ramp runs dark -> light.
    "sequential": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

KNOWN_MODELS = ("llama3.2-3b", "qwen3.5-4b")  # slots 1 and 2, in every chart
CONDITIONS = [str(c) for c in Condition]  # baseline, stress, recovery: the experiment's order
CONDITION_NAMES = {"baseline": "Baseline", "stress": "Stress", "recovery": "Recovery"}
CONDITION_SYMBOLS = {"baseline": "circle", "stress": "square", "recovery": "diamond"}
TEMPLATE_NAMES = {
    "invoice_total": "Invoice total",
    "product_units": "Product units",
    "top_products": "Top products",
    "customer_orders": "Customer orders",
    "invoice_customer": "Invoice to customer",
}
# Fixed order and colors; INFRA is gray because it is not scored.
FAILURE_ORDER = [
    FailureLabel.WRONG_TOOL,
    FailureLabel.INVALID_ARGS,
    FailureLabel.MISREAD,
    FailureLabel.WRONG_ANSWER,
    FailureLabel.INFRA,
]
FAILURE_NAMES = {
    "WRONG_TOOL": "Wrong tool",
    "INVALID_ARGS": "Invalid arguments",
    "MISREAD": "Misread result",
    "WRONG_ANSWER": "Wrong answer",
    "INFRA": "Infra error (not scored)",
}
MAX_SCATTER_MODELS = 3  # past three hues, some pair fails the all-pairs color checks


def _theme(dark: bool) -> dict:
    return DARK if dark else LIGHT


def model_colors(models: Iterable[str], dark: bool = False) -> dict[str, str]:
    """A fixed color per model: each known model owns its slot, the rest follow by name.

    A known model keeps its color even when the other is missing from the data, so Qwen is
    the same color in every run and chart. Build it from ALL models in the data, before
    filtering, so a filter never repaints the models that remain.
    """
    names = set(models)
    known = {m: i for i, m in enumerate(KNOWN_MODELS) if m in names}
    others = sorted(names - set(KNOWN_MODELS))
    palette = _theme(dark)["series"]
    if len(KNOWN_MODELS) + len(others) > len(palette):
        raise ValueError(f"{len(names)} models, but only {len(palette)} distinct colors")
    slots = {**known, **{m: len(KNOWN_MODELS) + i for i, m in enumerate(others)}}
    return {model: palette[slot] for model, slot in slots.items()}


def failure_colors(dark: bool = False) -> dict[str, str]:
    theme = _theme(dark)
    colors = dict(zip(map(str, FAILURE_ORDER[:4]), theme["series"], strict=False))
    colors[str(FailureLabel.INFRA)] = theme["axis"]
    return colors


# --- shared layout ------------------------------------------------------------------------


def _style(fig: go.Figure, title: str, subtitle: str, dark: bool) -> go.Figure:
    theme = _theme(dark)
    axis = {
        "showgrid": True,
        "gridcolor": theme["grid"],
        "gridwidth": 1,
        "linecolor": theme["axis"],
        "zeroline": False,
        "tickfont": {"color": theme["text_secondary"]},
        "title": {"font": {"color": theme["text_secondary"]}},
    }
    fig.update_layout(
        title={
            "text": title,
            "subtitle": {"text": subtitle, "font": {"color": theme["text_secondary"]}},
            "x": 0,
            "xanchor": "left",
        },
        font={"family": FONT, "color": theme["text"], "size": 13},
        paper_bgcolor=theme["surface"],
        plot_bgcolor=theme["surface"],
        margin={"l": 64, "r": 24, "t": 88, "b": 56},
        legend={"orientation": "h", "x": 0, "y": -0.18, "font": {"color": theme["text"]}},
        hoverlabel={"font": {"family": FONT}},
        barcornerradius=4,
    )
    fig.update_xaxes(**{**axis, "showgrid": False, "showline": True})
    fig.update_yaxes(**axis)
    return fig


def _empty(title: str, message: str, dark: bool) -> go.Figure:
    fig = _style(go.Figure(), title, message, dark)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _filter(df: pd.DataFrame, column: str, keep: Iterable[str] | None) -> pd.DataFrame:
    if keep is None:
        return df
    return df[df[column].isin(list(keep))]


def _selection(values: Sequence[str] | None, everything: str) -> str:
    return everything if values is None else ", ".join(values) or "nothing selected"


# --- 1. success by model x condition ------------------------------------------------------


def success_chart(
    df: pd.DataFrame,
    models: Sequence[str] | None = None,
    templates: Sequence[str] | None = None,
    dark: bool = False,
) -> go.Figure:
    """Grouped bars: success rate per condition, one bar per model, Wilson 95% CI whiskers."""
    title = "Success rate by condition"
    colors = model_colors(df["model"].unique(), dark)
    data = _filter(_filter(df, "model", models), "template", templates)
    subtitle = f"Templates: {_selection(templates, 'all')} · whiskers: 95% CI · infra excluded"
    if data.empty:
        return _empty(title, "No trials match these filters", dark)

    rates = metrics.success_rates(data)
    fig = go.Figure()
    for model in [m for m in colors if m in set(rates["model"])]:
        cells = rates[rates["model"] == model].set_index("condition").reindex(CONDITIONS)
        fig.add_bar(
            name=model,
            x=[CONDITION_NAMES[c] for c in CONDITIONS],
            y=cells["rate"],
            marker={"color": colors[model]},
            error_y={
                "type": "data",
                "array": cells["ci_high"] - cells["rate"],
                "arrayminus": cells["rate"] - cells["ci_low"],
                "color": _theme(dark)["text_secondary"],
                "thickness": 1.5,
                "width": 4,
            },
            customdata=cells[["successes", "n", "ci_low", "ci_high", "infra"]].to_numpy(),
            hovertemplate=(
                f"<b>{model}</b> · %{{x}}<br>Success %{{y:.0%}} (%{{customdata[0]}} of "
                "%{customdata[1]})<br>95% CI %{customdata[2]:.0%} to %{customdata[3]:.0%}"
                "<br>Infra errors excluded: %{customdata[4]}<extra></extra>"
            ),
        )
    _style(fig, title, subtitle, dark)
    fig.update_layout(barmode="group", bargap=0.45, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="Success rate")
    return fig


# --- 2. failure labels by condition -------------------------------------------------------


def failure_chart(
    df: pd.DataFrame,
    models: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    dark: bool = False,
) -> go.Figure:
    """Stacked bars: how many trials failed each way, per condition (and model)."""
    title = "Failures by condition"
    data = _filter(df, "model", models)
    counts = metrics.failure_counts(data) if not data.empty else pd.DataFrame()
    if not counts.empty:
        counts = _filter(counts, "failure_label", labels)
    if counts.empty:
        return _empty(title, "No failures match these filters", dark)

    model_list = [m for m in model_colors(df["model"].unique()) if m in set(counts["model"])]
    # One model: plain condition axis. Several: a model / condition axis, bars side by side.
    cells = [(m, c) for m in model_list for c in CONDITIONS]
    if len(model_list) == 1:
        x = [CONDITION_NAMES[c] for _, c in cells]
    else:
        x = [[m for m, _ in cells], [CONDITION_NAMES[c] for _, c in cells]]

    colors = failure_colors(dark)
    fig = go.Figure()
    for label in map(str, FAILURE_ORDER):
        rows = counts[counts["failure_label"] == label].set_index(["model", "condition"])
        if rows.empty:
            continue
        rows = rows.reindex(cells)
        fig.add_bar(
            name=FAILURE_NAMES[label],
            x=x,
            y=rows["count"].fillna(0),
            marker={"color": colors[label], "line": {"color": _theme(dark)["surface"], "width": 2}},
            customdata=rows[["share"]].to_numpy(),
            hovertemplate=(
                f"<b>{FAILURE_NAMES[label]}</b><br>%{{x}}<br>%{{y}} trials"
                + ("" if label == "INFRA" else "<br>%{customdata[0]:.0%} of scored trials")
                + "<extra></extra>"
            ),
        )
    subtitle = f"Models: {_selection(models, 'all')} · trials that failed, by first failure"
    _style(fig, title, subtitle, dark)
    fig.update_layout(barmode="stack", bargap=0.45, legend_traceorder="normal")
    fig.update_yaxes(title_text="Trials", rangemode="tozero")
    return fig


# --- 3. success by template x condition ---------------------------------------------------


def template_heatmap(
    df: pd.DataFrame, models: Sequence[str] | None = None, dark: bool = False
) -> go.Figure:
    """Heatmap: success rate per task template (rows) and condition (columns)."""
    title = "Success rate by task type"
    data = _filter(df, "model", models)
    if data.empty:
        return _empty(title, "No trials match these filters", dark)

    rates = metrics.success_rates(data, by=["template", "condition"])
    grid = rates.pivot(index="template", columns="condition", values="rate")
    grid = grid.reindex(index=list(TEMPLATES), columns=CONDITIONS)
    n = rates.pivot(index="template", columns="condition", values="n")
    n = n.reindex(index=list(TEMPLATES), columns=CONDITIONS)
    theme = _theme(dark)
    steps = theme["sequential"]
    scale = [[i / (len(steps) - 1), color] for i, color in enumerate(steps)]
    rows = [TEMPLATE_NAMES.get(t, t) for t in grid.index]
    cols = [CONDITION_NAMES[c] for c in grid.columns]

    fig = go.Figure(
        go.Heatmap(
            z=grid.to_numpy(),
            x=cols,
            y=rows,
            zmin=0,
            zmax=1,
            colorscale=scale,
            xgap=2,
            ygap=2,
            customdata=n.fillna(0).to_numpy(),
            hovertemplate=(
                "<b>%{y}</b> · %{x}<br>Success %{z:.0%} of %{customdata} scored trials"
                "<extra></extra>"
            ),
            colorbar={"tickformat": ".0%", "title": {"text": "Success"}, "thickness": 12},
        )
    )
    # One value per cell, in white or near-black by the cell's lightness.
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            value = grid.iat[i, j]
            dark_cell = (not math.isnan(value)) and ((value >= 0.5) != dark)
            fig.add_annotation(
                x=col,
                y=row,
                text="–" if math.isnan(value) else f"{value:.0%}",
                showarrow=False,
                font={"color": "#ffffff" if dark_cell else "#191919"},
            )
    subtitle = f"Models: {_selection(models, 'all')} · – means no scored trials"
    _style(fig, title, subtitle, dark)
    fig.update_xaxes(showline=False, side="top")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


# --- 4. success against cost --------------------------------------------------------------


def cost_scatter(
    df: pd.DataFrame,
    models: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    measure: str = "tokens",
    dark: bool = False,
) -> go.Figure:
    """Scatter: one point per model x condition, success rate against mean cost per trial.

    `measure` is "tokens" (every model) or "usd" (only models with a per-token price).
    """
    if measure not in ("tokens", "usd"):
        raise ValueError(f"measure must be 'tokens' or 'usd', got {measure!r}")
    title = "Success against cost per trial"
    colors = model_colors(df["model"].unique(), dark)
    data = _filter(_filter(df, "model", models), "condition", conditions)
    if data.empty:
        return _empty(title, "No trials match these filters", dark)

    table = metrics.success_rates(data).merge(metrics.cost_table(data), on=["model", "condition"])
    table = table.rename(columns={"n_x": "n"}).drop(columns="n_y")
    if measure == "tokens":
        table["x"] = table["mean_tokens"]
        x_title, x_hover = "Mean tokens per trial", "%{x:,.0f} tokens per trial"
    else:
        table["x"] = table["total_cost_usd"] / table["n"]
        x_title, x_hover = "Mean cost per trial (USD)", "$%{x:.4f} per trial"
    table = table.dropna(subset=["x", "rate"])
    if table.empty:
        reason = "No model in this selection has a dollar price" if measure == "usd" else ""
        return _empty(title, reason or "No scored trials match these filters", dark)
    if table["model"].nunique() > MAX_SCATTER_MODELS:
        raise ValueError(f"at most {MAX_SCATTER_MODELS} models fit one scatter; filter or facet")

    fig = go.Figure()
    for model in [m for m in colors if m in set(table["model"])]:
        points = table[table["model"] == model].copy()
        points["order"] = points["condition"].map(CONDITIONS.index)
        points = points.sort_values("order")
        fig.add_scatter(
            name=model,
            x=points["x"],
            y=points["rate"],
            mode="markers+text",
            text=[CONDITION_NAMES[c] for c in points["condition"]],
            textposition="middle right",
            textfont={"color": _theme(dark)["text_secondary"]},
            marker={
                "color": colors[model],
                "size": 12,
                "symbol": [CONDITION_SYMBOLS[c] for c in points["condition"]],
                "line": {"color": _theme(dark)["surface"], "width": 2},
            },
            error_y={
                "type": "data",
                "array": points["ci_high"] - points["rate"],
                "arrayminus": points["rate"] - points["ci_low"],
                "color": colors[model],
                "thickness": 1,
                "width": 0,
            },
            customdata=points[["successes", "n"]].to_numpy(),
            hovertemplate=(
                f"<b>{model}</b> · %{{text}}<br>Success %{{y:.0%}} (%{{customdata[0]}} of "
                f"%{{customdata[1]}})<br>{x_hover}<extra></extra>"
            ),
        )
    units = "tokens" if measure == "tokens" else "US dollars, priced models only"
    subtitle = f"One point per model and condition · cost in {units} · whiskers: 95% CI"
    _style(fig, title, subtitle, dark)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title_text="Success rate")
    # Room on the right for the condition label beside the right-most point.
    fig.update_xaxes(showgrid=True, title_text=x_title, range=[0, table["x"].max() * 1.2])
    return fig


# --- 5. revenue by month (Data tab) -------------------------------------------------------


def revenue_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue per month and country: a small table the Data tab can read without raw data."""
    table = df.groupby(["Month", "Country"], as_index=False)["Revenue"].sum()
    table["Revenue"] = table["Revenue"].round(2)
    return table.sort_values(["Month", "Country"]).reset_index(drop=True)


def month_labels(months: Iterable[str]) -> list[str]:
    """Short axis labels for "YYYY-MM" months: the year only on the first month and on January."""
    labels = []
    for i, month in enumerate(months):
        stamp = pd.Timestamp(f"{month}-01")
        show_year = i == 0 or stamp.month == 1
        labels.append(f"{stamp:%b}<br>{stamp:%Y}" if show_year else f"{stamp:%b}")
    return labels


def revenue_chart(
    df: pd.DataFrame, countries: Sequence[str] | None = None, dark: bool = False
) -> go.Figure:
    """Line: total revenue per month for the selected countries (all by default).

    Takes the clean retail data or the revenue_by_month() table: both have Month, Country and
    Revenue. A month after LAST_FULL_MONTH is marked as partial (the data stops on 9 Dec 2011).
    """
    title = "Revenue by month"
    data = _filter(df, "Country", countries)
    if data.empty:
        return _empty(title, "No sales match these countries", dark)

    monthly = data.groupby("Month", as_index=False)["Revenue"].sum().sort_values("Month")
    theme = _theme(dark)
    color = theme["series"][0]
    fig = go.Figure(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["Revenue"],
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"color": color, "size": 8, "line": {"color": theme["surface"], "width": 2}},
            hovertemplate="<b>%{x}</b><br>£%{y:,.2f}<extra></extra>",
            showlegend=False,
        )
    )
    partial = monthly[monthly["Month"] > LAST_FULL_MONTH]
    for _, row in partial.iterrows():
        fig.add_annotation(
            x=row["Month"],
            y=row["Revenue"],
            text="partial month",
            showarrow=False,
            yshift=-18,  # below: the line comes down into a partial month from above
            font={"color": theme["text_secondary"], "size": 11},
        )
    subtitle = f"Countries: {_selection(countries, 'all')} · cleaned sales, in pounds"
    _style(fig, title, subtitle, dark)
    fig.update_xaxes(
        type="category",
        title_text="Month",
        tickvals=list(monthly["Month"]),
        ticktext=month_labels(monthly["Month"]),
        tickangle=0,
    )
    fig.update_yaxes(tickprefix="£", tickformat="~s", rangemode="tozero", title_text="Revenue")
    return fig
