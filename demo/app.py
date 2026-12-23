"""Live demo: ask a question about a database and watch the agent work it out.

    streamlit run demo/app.py

Runs the A3 agent (loop, context manager, verifier) as the benchmark does. The one difference: a
model on this computer gets more time per question, because a laptop is much slower.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))       # `streamlit run` only puts demo/ on the path

from eval.run_bird import GOLD_FAILED, db_path, is_correct, load_items, split_items  # noqa: E402
from harness import models  # noqa: E402
from harness.env import load_env_file  # noqa: E402
from harness.loop import AgentConfig, run_question  # noqa: E402
from harness.tools import SQLSandbox  # noqa: E402
from harness.tracing import Tracer  # noqa: E402

DATA = Path(os.environ.get("SQLPILOT_DATA", ROOT / "data" / "minidev" / "MINIDEV"))
DB_ROOT = DATA / "dev_databases"
DEFAULT_MODEL = {"nebius": "Qwen/Qwen3-30B-A3B-Instruct-2507", "ollama": "qwen3:4b-instruct",
                 "groq": "openai/gpt-oss-120b", "llamacpp": "local"}
LOCAL = {"ollama", "llamacpp"}
LOCAL_SECONDS = 900                 # per question; the benchmark's A3 limit is 180
OWN_QUESTION = "Write my own question"
SHOWN_ROWS = 200


class LiveTracer(Tracer):
    """Hands every event to the page as it happens, instead of writing a file."""

    def __init__(self, on_event):
        super().__init__(None)
        self.on_event = on_event

    def log(self, event: str, **fields) -> None:
        self.on_event({"event": event, **fields})


@st.cache_data
def example_questions(data_file: str) -> dict[str, list[dict]]:
    """The benchmark's dev questions by database, simple ones first (the test split stays out)."""
    order = ["simple", "moderate", "challenging"]
    by_db: dict[str, list[dict]] = {}
    for item in sorted(split_items(load_items(data_file), "dev"), key=lambda i: order.index(i["difficulty"])):
        by_db.setdefault(item["db_id"], []).append(item)
    return by_db


def short(text: str, lines: int = 8) -> str:
    rows = text.splitlines()
    return "\n".join(rows[:lines] + ([f"... {len(rows) - lines} more lines"] if len(rows) > lines else []))


def show_step(ev: dict) -> None:
    """One agent event in plain words."""
    if ev["event"] == "tool":
        try:
            args = json.loads(ev["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        args = args if isinstance(args, dict) else {}
        table = args.get("table", "?")
        text = {"list_tables": "Listed the tables", "describe_table": f"Read the columns of `{table}`",
                "sample_rows": f"Looked at example rows of `{table}`", "run_sql": "Ran a test query",
                "final_answer": "Submitted an answer"}.get(ev["name"], f"Called `{ev['name']}`")
        st.markdown(f"**Step {ev['step']}.** {text}" + ("" if ev["ok"] else " (it failed)"))
        if args.get("sql"):
            st.code(args["sql"], language="sql", wrap_lines=True)
        if ev["name"] != "final_answer" or not ev["ok"]:
            st.code(short(ev["output"]), language=None, wrap_lines=ev["name"] == "list_tables")
    elif ev["event"] == "verdict":
        said = {"pass": "looks right", "revise": "asked for a fix", "abstain": "cannot be answered"}
        st.markdown(f"**Verifier:** {said.get(ev['verdict'], ev['verdict'])}. {ev['reason']}")


def show_result(run: dict) -> None:
    res, db = run["result"], db_path(DB_ROOT, run["db_id"])
    if res["status"] == "answered":
        st.success("Answer: the verifier passed this query.")
        cols, rows = SQLSandbox(db).execute(res["sql"], max_rows=SHOWN_ROWS)
        names = [c if cols.count(c) == 1 else f"{c} ({i + 1})" for i, c in enumerate(cols)]
        st.dataframe(pd.DataFrame(rows[:SHOWN_ROWS], columns=names), hide_index=True)
        if len(rows) > SHOWN_ROWS:
            st.caption(f"First {SHOWN_ROWS} rows only.")
        st.code(res["sql"], language="sql", wrap_lines=True)
    elif res["status"] == "abstained":
        st.warning("Not sure, so no answer. The verifier did not accept what the agent found.")
        st.caption(res["detail"])
    elif res["status"] == "budget":
        st.warning(f"No answer: the agent reached its {res['detail']} first.")
    elif res["detail"].startswith("APIConnectionError"):
        provider = run["model"].split(":")[0]
        st.error(f"Could not reach {provider}. " + (
            "It has to be installed and running on this computer. Start it, or choose another model "
            "provider on the left." if provider in LOCAL else "Check your internet connection."))
    else:
        st.error(f"The run stopped with an error. {res['detail']}")
    if res["status"] in ("abstained", "budget") and res["sql"]:
        with st.expander("The query it was holding"):
            st.code(res["sql"], language="sql", wrap_lines=True)

    if run["gold"] and res["status"] == "answered":
        ok, note = is_correct(db, res["sql"], run["gold"])
        if note.startswith(GOLD_FAILED):
            st.info("This example could not be checked: the benchmark's own query failed.")
        elif ok:
            st.info("Checked: this matches the benchmark's reference answer.")
        else:
            st.error("Checked: this does not match the benchmark's reference answer, so our results would "
                     "count it as a false success. The match is strict; compare the two queries yourself.")
            with st.expander("The benchmark's reference query"):
                st.code(run["gold"], language="sql", wrap_lines=True)
    st.caption(f"{res['steps']} steps, {res['prompt_tokens'] + res['completion_tokens']:,} tokens, "
               f"{res['seconds']:.1f} s, {run['model']}")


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
    default = os.environ.get("SQLPILOT_PROVIDER") or ("nebius" if os.environ.get("NEBIUS_API_KEY") else "ollama")
    provider = st.selectbox("Model provider", names, index=names.index(default))
    model_name = st.text_input("Model", DEFAULT_MODEL.get(provider, ""), key=f"model_{provider}")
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
            local = provider in LOCAL
            model = models.ChatModel(provider, model_name.strip(), max_tokens=2048, max_retries=0 if local else 2,
                                     request_timeout_s=LOCAL_SECONDS if local else 120)
        except RuntimeError as e:       # the provider's API key is not set
            st.error(f"{e}. You can put it in a `.env` file in the project folder.")
            st.stop()
        cfg = AgentConfig.from_dict(yaml.safe_load((ROOT / "eval/configs/A3.yaml").read_text(encoding="utf-8")))
        if local:
            cfg.max_seconds = LOCAL_SECONDS
        sandbox = SQLSandbox(db_path(DB_ROOT, db_id), timeout_s=cfg.sql_timeout_s, max_rows=cfg.max_rows)
        q, hint, events = question.strip(), evidence.strip(), []

        with st.status("Working on it...", expanded=True) as box:
            def on_event(ev: dict) -> None:
                events.append(ev)
                show_step(ev)

            result = run_question(model, sandbox, q, hint, cfg, LiveTracer(on_event))
            box.update(label="What the agent did", state="complete", expanded=False)
        # an edited example is a different question, so the reference answer no longer applies
        same = q == item.get("question", "").strip() and hint == item.get("evidence", "").strip()
        st.session_state["run"] = {"question": q, "db_id": db_id, "model": f"{provider}:{model_name.strip()}",
                                   "events": events, "result": result.to_dict(),
                                   "gold": item["SQL"] if item and same else None}
        show_result(st.session_state["run"])
    elif "run" in st.session_state:     # keep the last answer when another control changes
        last = st.session_state["run"]
        st.caption(f"Last question ({last['db_id']}): {last['question']}")
        with st.status("What the agent did", state="complete", expanded=False):
            for ev in last["events"]:
                show_step(ev)
        show_result(last)
