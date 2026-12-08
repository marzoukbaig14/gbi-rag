"""Streamlit app for the GBI Green Globes RAG assistant.

Run with: uv run streamlit run app/streamlit_app.py

Pages (ADR 0006): Workspace (default), a mock NC 2021 questionnaire with a live score estimate and
the assistant built in; and Ask, free chat about NC 2021 with an optional question focus.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))  # app/ modules (ui, pages) import each other

import ask_page  # noqa: E402
import ui  # noqa: E402
import workspace_page  # noqa: E402

st.set_page_config(page_title="GBI Green Globes assistant", page_icon="🌿", layout="wide")

problem = ui.check_ready()
if problem:
    st.title("GBI Green Globes assistant")
    st.error(problem)
    st.stop()

ui.load_embedder()
if not ui.warm_model():
    st.warning("The language model didn't respond to the warm-up. Answers may fail until Ollama is running.")

pages = [st.Page(workspace_page.render, title="Workspace", icon="📋", url_path="workspace", default=True),
         st.Page(ask_page.render, title="Ask", icon="💬", url_path="ask")]
st.navigation(pages).run()
