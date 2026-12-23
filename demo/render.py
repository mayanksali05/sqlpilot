"""How a run looks on the page. Shared by the live demo (app.py) and the replay (replay.py).

Nothing here needs a model or a database: a run carries its result rows and its check with it.

    question, db_id, model
    events      trace events: model, tool, verdict
    result      RunResult.to_dict()
    table       [columns, rows] of the final SQL, if it answered
    gold        the benchmark's reference query, or None for the user's own question
    gold_table  [columns, rows] of the reference query (optional)
    match       does the final SQL match the reference? None if it was not or could not be checked
"""
from __future__ import annotations

import json
import re

import pandas as pd
import streamlit as st

LOCAL = {"ollama", "llamacpp"}
SHOWN_ROWS = 200


def plain(text: str) -> str:
    """Text from the data or a model, safe inside st.markdown ("$5 to $9" is a formula there)."""
    return re.sub(r"([\\`*_\[\]<>$~:#])", r"\\\1", text)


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
        st.markdown(f"**Verifier:** {said.get(ev['verdict'], ev['verdict'])}. {plain(ev['reason'])}")
    elif ev["event"] == "model" and not ev["tool_calls"] and ev["content"].strip():
        # small models often type their answer; without this the verdict comes out of nowhere
        st.markdown(f"**Step {ev['step']}.** Replied in text instead of using a tool")
        st.code(ev["content"].strip(), language=None, wrap_lines=True)


def show_table(cols: list[str], rows: list) -> None:
    names = [c if cols.count(c) == 1 else f"{c} ({i + 1})" for i, c in enumerate(cols)]
    st.dataframe(pd.DataFrame(rows[:SHOWN_ROWS], columns=names), hide_index=True)
    if len(rows) > SHOWN_ROWS:
        st.caption(f"First {SHOWN_ROWS} rows only.")


def show_result(run: dict) -> None:
    res, match = run["result"], run["match"]
    if res["status"] == "answered":
        st.success("Answer: the verifier passed this query.")
        show_table(*run["table"])
        st.code(res["sql"], language="sql", wrap_lines=True)
    elif res["status"] == "abstained":
        st.warning("Not sure, so no answer. The verifier did not accept what the agent found.")
        st.caption(plain(res["detail"]))
    elif res["status"] == "budget":
        st.warning(f"No answer: the agent reached its {res['detail']} first.")
    elif res["detail"].startswith("APIConnectionError"):
        provider = run["model"].split(":")[0]
        st.error(f"Could not reach {provider}. " + (
            "It has to be installed and running on this computer. Start it, or choose another model "
            "provider on the left." if provider in LOCAL else "Check your internet connection."))
    else:
        st.error(f"The run stopped with an error. {plain(res['detail'])}")
    if res["status"] in ("abstained", "budget") and res["sql"]:
        with st.expander("The query it was holding"):
            st.code(res["sql"], language="sql", wrap_lines=True)

    if run["gold"] and res["status"] == "answered":
        if match is None:
            st.info("This example could not be checked: the benchmark's own query failed.")
        elif match:
            st.info("Checked: this matches the benchmark's reference answer.")
        else:
            st.error("Checked: this does not match the benchmark's reference answer, so our results "
                     "count it as a false success. The match is strict; compare the two queries yourself.")
    elif match is not None:
        st.info("Checked: the query it was holding " + ("matches" if match else "does not match")
                + " the benchmark's reference answer.")
    if match is False:
        with st.expander("The benchmark's reference query"):
            st.code(run["gold"], language="sql", wrap_lines=True)
            if run.get("gold_table"):
                show_table(*run["gold_table"])
    st.caption(f"{res['steps']} steps, {res['prompt_tokens'] + res['completion_tokens']:,} tokens, "
               f"{res['seconds']:.1f} s, {run['model']}")
