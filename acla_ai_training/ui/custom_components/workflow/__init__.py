"""The canvas runs locally in Streamlit, with no frontend build or external assets."""

from pathlib import Path

import streamlit as st

_ASSETS = Path(__file__).parent
SHELL_CSS = _ASSETS / "shell.css"
canvas = st.components.v2.component(
    "acla_workflow",
    html=(_ASSETS / "canvas.html").read_text(encoding="utf-8"),
    css=(_ASSETS / "canvas.css").read_text(encoding="utf-8"),
    js=(_ASSETS / "canvas.js").read_text(encoding="utf-8"),
)
