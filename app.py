"""Streamlit entry point. Run with: uv run streamlit run app.py"""

import streamlit as st

from arl import __version__

st.set_page_config(page_title="Agent Reliability Lab", layout="wide")
st.title("Agent Reliability Lab")
st.caption(f"v{__version__} · under construction")

tab_experiment, tab_results, tab_failures, tab_data = st.tabs(
    ["Experiment", "Results", "Failures", "Data"]
)
with tab_experiment:
    st.info("Configure models, tasks and conditions, then launch or load a run.")
with tab_results:
    st.info("Charts 1, 3 and 4 go here.")
with tab_failures:
    st.info("Chart 2 and the trace explorer go here.")
with tab_data:
    st.info("Revenue by month with a country filter goes here.")
