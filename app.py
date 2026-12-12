"""Streamlit entry point. Run with: uv run streamlit run app.py"""

import streamlit as st
from dotenv import load_dotenv

from arl import __version__
from arl.dashboard import views

load_dotenv()  # only "Run one task LIVE" needs keys; everything else reads saved results
st.set_page_config(page_title="Agent Reliability Lab", layout="wide")
views.render(__version__)
