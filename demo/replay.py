"""Replay demo: watch saved runs of the A3 agent. No model, API key or benchmark download needed.

    streamlit run demo/replay.py

The page itself is demo/replay.html, and the runs are demo/replay_runs.json (written by
demo/build_replay.py). This file puts the two together and lets the page fill the window.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent

# "<" is escaped so no text in the data can end the script tag it sits in
runs = (HERE / "replay_runs.json").read_text(encoding="utf-8").replace("<", "\\u003c")
page = (HERE / "replay.html").read_text(encoding="utf-8").replace("__DATA__", runs)

st.set_page_config(page_title="SQLPilot replay", layout="wide")
st.html("""<style>
[data-testid="stHeader"], [data-testid="stToolbar"] { display: none; }
[data-testid="stMainBlockContainer"] { padding: 0; max-width: none; }
[data-testid="stMain"] { overflow: hidden; }
iframe { display: block; border: 0; height: 100vh !important; height: 100dvh !important; }
</style>""")
st.iframe(page, height=860)       # the fallback height if a Streamlit update renames the parts above
