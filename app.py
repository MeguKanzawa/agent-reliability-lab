"""Streamlit entry point. Run with: uv run streamlit run app.py

The dashboard replays the saved runs in results/ and never calls a model, so it needs no .env.
"""

import streamlit as st

from arl import __version__
from arl.dashboard import views

st.set_page_config(page_title="Agent Reliability Lab", layout="wide")
views.render(__version__)
