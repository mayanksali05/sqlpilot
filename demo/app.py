"""The older live page, made with Streamlit's own parts. The newer one is demo/live.py.

    streamlit run demo/app.py

Runs the A3 agent (loop, context manager, verifier) as the benchmark does. The one difference: a
model on this computer gets more time per question, because a laptop is much slower.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))       # `streamlit run` only puts demo/ on the path

from demo import agent  # noqa: E402
from demo.render import LOCAL, SHOWN_ROWS, show_result, show_step  # noqa: E402
from eval.run_bird import GOLD_FAILED, db_path, is_correct  # noqa: E402
from harness import models  # noqa: E402
from harness.env import load_env_file  # noqa: E402
from harness.loop import run_question  # noqa: E402
from harness.tools import SQLSandbox  # noqa: E402

DATA = agent.data_dir()
DB_ROOT = DATA / "dev_databases"
OWN_QUESTION = "Write my own question"
example_questions = st.cache_data(agent.example_questions)


def check(run: dict) -> dict:
    """Add what the page shows next to an answer: its rows, and whether they match the reference."""
    res, db = run["result"], db_path(DB_ROOT, run["db_id"])
    run["table"] = run["match"] = None
    if res["status"] == "answered":
        run["table"] = SQLSandbox(db).execute(res["sql"], max_rows=SHOWN_ROWS)
        if run["gold"]:
            ok, note = is_correct(db, res["sql"], run["gold"])
            run["match"] = None if note.startswith(GOLD_FAILED) else ok
    return run


st.set_page_config(page_title="SQLPilot demo", layout="centered")
st.title("SQLPilot")
st.write("Ask a question about a database in plain English. The agent writes the SQL, tests it, and a "
         "verifier checks it. If the verifier is not satisfied, you get \"not sure\" instead of a guess.")

data_file = DATA / "mini_dev_sqlite.json"
if not data_file.exists():
    st.info(f"No benchmark data in `{DATA}`. See `data/README.md` to download it.")
    st.stop()
load_env_file(ROOT / ".env")
examples = example_questions(str(data_file))

with st.sidebar:
    db_ids = sorted(p.name for p in DB_ROOT.iterdir() if db_path(DB_ROOT, p.name).exists())
    db_id = st.selectbox("Database", db_ids, index=db_ids.index("superhero") if "superhero" in db_ids else 0)
    st.caption("Tables: " + ", ".join(SQLSandbox(db_path(DB_ROOT, db_id)).list_tables()))
    names = list(models.PROVIDERS)
    provider = st.selectbox("Model provider", names, index=names.index(agent.default_provider()))
    model_name = st.text_input("Model", agent.DEFAULT_MODEL.get(provider, ""), key=f"model_{provider}")
    if provider in LOCAL:
        st.caption(f"Free and private, but slow, and it can make a laptop hot. {provider} must be running "
                   "on this computer.")
    else:
        st.caption(f"Your question and parts of the database are sent to {provider}, and may cost money.")

choices = {i["question"]: i for i in examples.get(db_id, [])}
picked = st.selectbox("Example question", [*choices, OWN_QUESTION], key=f"example_{db_id}")
item = choices.get(picked, {})
question = st.text_area("Question", item.get("question", ""), key=f"question_{db_id}_{picked}", height=80)
evidence = st.text_input("Hint (optional: explains a term or a column)", item.get("evidence", ""),
                         key=f"hint_{db_id}_{picked}")

asked = st.button("Ask", type="primary", disabled=not (question.strip() and model_name.strip()))
answer_area = st.empty()
if asked:
    st.session_state.pop("run", None)
    # Streamlit keeps old output on screen until a run ends. Clear it now, or the last answer
    # would sit under the new question. The pause lets the clear reach the browser first.
    answer_area.empty()
    time.sleep(0.1)

with answer_area.container():
    if asked:
        try:
            model = agent.model_for(provider, model_name.strip())
        except RuntimeError as e:       # the provider's API key is not set
            st.error(f"{e}. You can put it in a `.env` file in the project folder.")
            st.stop()
        cfg = agent.config_for(provider)
        sandbox = SQLSandbox(db_path(DB_ROOT, db_id), timeout_s=cfg.sql_timeout_s, max_rows=cfg.max_rows)
        q, hint, events = question.strip(), evidence.strip(), []

        with st.status("Working on it...", expanded=True) as box:
            def on_event(ev: dict) -> None:
                events.append(ev)
                show_step(ev)

            result = run_question(model, sandbox, q, hint, cfg, agent.LiveTracer(on_event))
            box.update(label="What the agent did", state="complete", expanded=False)
        # an edited example is a different question, so the reference answer no longer applies
        same = q == item.get("question", "").strip() and hint == item.get("evidence", "").strip()
        st.session_state["run"] = check({
            "question": q, "db_id": db_id, "model": f"{provider}:{model_name.strip()}", "events": events,
            "result": result.to_dict(), "gold": item["SQL"] if item and same else None})
        show_result(st.session_state["run"])
    elif "run" in st.session_state:     # keep the last answer when another control changes
        last = st.session_state["run"]
        st.caption(f"Last question ({last['db_id']}): {last['question']}")
        with st.status("What the agent did", state="complete", expanded=False):
            for ev in last["events"]:
                show_step(ev)
        show_result(last)
