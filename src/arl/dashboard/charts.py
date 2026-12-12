"""The dashboard's charts. Person A writes them; arl.dashboard.views calls them.

Contract stub for Person A to review and fill in. The rules:

- Each function gets rows that views.py has already filtered with the dashboard's controls,
  and returns a Plotly figure. It does not call Streamlit.
- Trial rows have the columns in arl.storage.repository.FRAME_COLUMNS, one row per trial.
  `success` is a nullable boolean: <NA> means no outcome (an INFRA trial, or a run that is
  not scored yet). Leave those rows out of success rates.
- Until a function is written it raises NotImplementedError, and the dashboard shows a note
  in its place. Never draw placeholder numbers.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
import plotly.graph_objects as go

_TODO = "Person A writes the dashboard charts"


def success_by_condition(trials: pd.DataFrame) -> go.Figure:
    """Chart 1: success rate per model and condition, as grouped bars with 95% CI whiskers.

    Controls (in views.py): model and task template.
    """
    raise NotImplementedError(_TODO)


def failure_distribution(failed: pd.DataFrame) -> go.Figure:
    """Chart 2: failed trials per condition, stacked by failure label (FailureLabel).

    Controls: model and failure type. `failed` holds only trials with a failure label.
    """
    raise NotImplementedError(_TODO)


def success_heatmap(trials: pd.DataFrame) -> go.Figure:
    """Chart 3: success rate per task template (rows) and condition (columns), as a heatmap.

    Control: model.
    """
    raise NotImplementedError(_TODO)


def cost_vs_success(trials: pd.DataFrame, measure: Literal["tokens", "dollars"]) -> go.Figure:
    """Chart 4: one point per model and condition: success rate against the mean tokens per
    trial (input + output), or the mean dollars per trial (cost_usd, <NA> for a model with
    no price).

    Controls: model and condition, and the measure.
    """
    raise NotImplementedError(_TODO)


def revenue_by_month(sales: pd.DataFrame) -> go.Figure:
    """Data tab: revenue per month (the Month and Revenue columns of the cleaned data).

    Control: country. `sales` holds the cleaned rows of the countries picked, or all rows.
    """
    raise NotImplementedError(_TODO)
