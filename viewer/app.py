"""Trace viewer: step through what the agent did on one question.

    streamlit run viewer/app.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SQLPilot traces", layout="wide")
st.title("SQLPilot trace viewer")

trace_files = sorted(Path("traces").glob("*.jsonl"))
if not trace_files:
    st.info("No traces yet. Run eval/run_bird.py first; traces land in traces/.")
    st.stop()

path = st.sidebar.selectbox("Trace file", trace_files, format_func=lambda p: p.name)

by_q: dict[str, list[dict]] = defaultdict(list)
with Path(path).open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            ev = json.loads(line)
            by_q[str(ev.get("qid"))].append(ev)

results = {q: next((e for e in evs if e["event"] == "result"), {}) for q, evs in by_q.items()}
statuses = sorted({r.get("status", "?") for r in results.values()})
picked = st.sidebar.multiselect("Status", statuses, default=statuses)
qids = [q for q in by_q if results[q].get("status", "?") in picked]
if not qids:
    st.warning("No questions match the filter.")
    st.stop()

qid = st.sidebar.selectbox("Question id", qids)
res = results[qid]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Status", res.get("status", "?"))
c2.metric("Steps", res.get("steps", 0))
c3.metric("Tokens", res.get("prompt_tokens", 0) + res.get("completion_tokens", 0))
c4.metric("Seconds", res.get("seconds", 0))
if res.get("sql"):
    st.subheader("Final SQL")
    st.code(res["sql"], language="sql")
if res.get("detail"):
    st.caption(res["detail"])

st.subheader("Steps")
for ev in by_q[qid]:
    kind = ev["event"]
    if kind == "model":
        with st.expander(f"Step {ev.get('step')} · model · {ev.get('prompt_tokens', 0)} in / "
                         f"{ev.get('completion_tokens', 0)} out · {ev.get('latency_s', 0)}s"):
            if ev.get("content"):
                st.write(ev["content"])
            for call in ev.get("tool_calls", []):
                st.code(f"{call['name']}({call['arguments']})", language="json")
    elif kind == "tool":
        icon = "ok" if ev.get("ok") else "ERROR"
        with st.expander(f"Step {ev.get('step')} · tool {ev.get('name')} · {icon}"):
            st.code(ev.get("arguments", ""), language="json")
            st.text(ev.get("output", ""))
    elif kind == "verdict":
        with st.expander(f"Step {ev.get('step')} · verifier · {ev.get('verdict')}", expanded=True):
            st.write(ev.get("reason", ""))
            for issue in ev.get("issues", []):
                st.write(f"- {issue}")
