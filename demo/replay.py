"""Replay demo: watch saved runs of the A3 agent. No model, API key or benchmark download needed.

    streamlit run demo/replay.py

Everything on the page comes from demo/replay_runs.json, which demo/build_replay.py writes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # `streamlit run` only adds demo/

from demo.render import plain, show_result, show_step  # noqa: E402

RUNS = Path(__file__).with_name("replay_runs.json")
PAUSE = 0.8         # seconds between steps; the real timing is under each result
ALL = "all"


@st.cache_data
def load() -> dict:
    return json.loads(RUNS.read_text(encoding="utf-8"))


st.set_page_config(page_title="SQLPilot replay", layout="centered")
st.title("SQLPilot replay")
st.write("SQLPilot answers questions about a database: an AI agent writes the SQL and tests it, then a "
         "verifier checks it. If the verifier is not satisfied, you get \"not sure\" instead of a guess.")
st.info("These are recorded runs from our benchmark test. No model is running on this page. The questions "
        "were picked at random, so the agent's mistakes are here too. The check against the reference answer "
        "is strict, so some reasonable answers count as wrong.")

data = load()
with st.sidebar:
    model = st.radio("Model that made the runs", data["models"], format_func=lambda m: m["name"])
    wanted = st.selectbox("Show runs that ended", [ALL, *model["full_run"]])
    ended = [r["outcome"] for r in model["runs"]]
    st.markdown("| Ended | Full test | Here |\n| --- | --- | --- |\n" + "\n".join(
        f"| {o} | {n} | {ended.count(o)} |" for o, n in model["full_run"].items()))
    left_out = model["not_graded"]
    st.caption(f"The full test is {sum(model['full_run'].values()) + len(left_out)} questions."
               + (f" {len(left_out)} could not be graded (the reference query timed out) and are left out."
                  if left_out else "")
               + f" The {len(ended)} here keep the same mix and were drawn at random with a fixed seed.")
    st.caption("\"Right\" is strict: the answer must return exactly the same set of rows as the benchmark's "
               "reference query. One extra column makes it wrong.")

runs = [r for r in model["runs"] if wanted in (ALL, r["outcome"])]
run = st.selectbox("Question", runs, format_func=lambda r: f"{r['question']} ({r['db_id']})",
                   key=f"question_{model['name']}_{wanted}")
st.markdown(f"**{plain(run['question'].strip())}**")
st.caption(f"Recorded with {model['name']} on {model['ran_on']}. Database: {plain(run['db_id'])}. "
           f"Difficulty: {run['difficulty']}."
           + (f" Hint given to the agent: {plain(run['evidence'])}" if run["evidence"] else ""))

play = st.button("Watch the agent", type="primary")
area = st.empty()
if play:
    area.empty()        # clear the last replay first, or it would sit under the new one
    time.sleep(0.1)
    with area.container():
        with st.status("Replaying the recorded steps...", expanded=True) as box:
            for ev in run["events"]:
                show_step(ev)
                time.sleep(PAUSE)
            box.update(label="What the agent did (open to see every step)", state="complete", expanded=False)
        show_result(run)

st.divider()
st.caption("Questions, hints, reference queries and database rows are from "
           "[BIRD Mini-Dev](https://github.com/bird-bench/mini_dev) (Li et al., \"Can LLM Already Serve as A "
           "Database Interface?\", NeurIPS 36), licensed "
           "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: "
           f"{data['changes']} The saved runs are shared under the same licence. "
           "BIRD's authors do not endorse this page.")
