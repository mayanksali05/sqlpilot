"""Build demo/replay_runs.json: the saved A3 runs that demo/replay.py plays back.

    python demo/build_replay.py --trace-30b A3_30b_trace.jsonl --trace-4b A3_4b_trace.jsonl ^
        --data data/minidev/MINIDEV/mini_dev_sqlite.json --db-root data/minidev/MINIDEV/dev_databases

No model is called. The steps come from the traces, the outcomes from the committed files in results/.
Traces do not hold the full rows of the final answer, so the saved final SQL and the reference SQL
are run again here on the same databases, and the check is compared with the one in results/.

Which questions: PER_MODEL per model, picked at random with a fixed seed so nobody chooses the good
ones. Each outcome gets its share of the full run (largest remainder). See pick().
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.render import SHOWN_ROWS  # noqa: E402
from eval.run_bird import SPLIT_SEED, db_path, is_correct, load_items  # noqa: E402
from eval.verifier_effect import effect  # noqa: E402
from harness.tools import SQLSandbox  # noqa: E402
from harness.tracing import read_trace  # noqa: E402

OUT = ROOT / "demo" / "replay_runs.json"
PER_MODEL = 15
SEED = SPLIT_SEED       # the seed the project already uses for its dev/test split
OUTCOMES = ["right", "wrong", "not sure", "no answer"]
CONFIGS = ["A0", "A1", "A2", "A3"]
CONTACT = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\(\d{3}\) ?\d{3}-\d{4}")      # e-mail, US phone
MODELS = {
    "30b": {"name": "Qwen3-30B-A3B-Instruct-2507", "ran_on": "a hosted API (Nebius Token Factory)",
            "results": "results/A3_qwen3-30b-a3b_test_api.jsonl"},
    "4b": {"name": "Qwen3-4B-Instruct", "ran_on": "Ollama on Kaggle",
           "results": "results/A3_qwen3-4b-instruct_test.jsonl"},
}


def outcome(row: dict) -> str:
    if row["status"] == "answered":
        return "right" if row["correct"] else "wrong"
    return "not sure" if row["status"] == "abstained" else "no answer"      # budget or error


def graded(rows: list[dict]) -> list[dict]:
    """Without the rows whose reference query failed: there is nothing to compare those with."""
    return [r for r in rows if not r["gold_failed"]]


def full_test(a3_results: str) -> dict:
    """The numbers on the opening page: every config's outcomes, and the verifier's own effect.

    Counted from results/ exactly as eval/score.py does, so a row that could not be graded is wrong.
    """
    files = {c: ROOT / a3_results.replace("/A3_", f"/{c}_") for c in CONFIGS}
    rows = {c: read_trace(f) for c, f in files.items()}
    e = effect(rows["A3"], read_trace(files["A3"].with_name(files["A3"].stem + "_first_answers.jsonl")))
    before_after = {name: [round(e[key][side] * e["n"]) for side in ("off", "on")]
                    for name, key in (("right", "EX"), ("wrong", "false_success"))}
    return {"questions": e["n"],
            "configs": {c: {o: Counter(map(outcome, rows[c]))[o] for o in OUTCOMES} for c in CONFIGS},
            "verifier": before_after | {"rejected": {"right": e["right_flagged"], "wrong": e["wrong_flagged"]}}}


def shares(counts: dict[str, int], n: int) -> dict[str, int]:
    """Split n over the outcomes like the full run (largest remainder)."""
    total = sum(counts.values())
    exact = {o: n * counts.get(o, 0) / total for o in OUTCOMES}
    out = {o: int(x) for o, x in exact.items()}
    for o in sorted(OUTCOMES, key=lambda o: out[o] - exact[o])[:n - sum(out.values())]:
        out[o] += 1
    return out


def pick(rows: list[dict], n: int = PER_MODEL, seed: int = SEED) -> list[int]:
    """The question ids to show, in id order. Same rows, same pick."""
    ids = {o: sorted(r["question_id"] for r in graded(rows) if outcome(r) == o) for o in OUTCOMES}
    rng = random.Random(seed)
    want = shares({o: len(ids[o]) for o in OUTCOMES}, n)
    return sorted(q for o in OUTCOMES for q in rng.sample(ids[o], want[o]))


def hide_contacts(value):
    """The databases hold e-mail addresses and phone numbers; no need to put those on a web page."""
    if isinstance(value, str):
        return CONTACT.sub("[hidden]", value)
    if isinstance(value, (list, tuple)):
        return [hide_contacts(v) for v in value]
    return value


def shown_event(ev: dict, start: float, clean=hide_contacts) -> dict:
    """The parts of a trace event that the page uses. `at` is seconds since the run started."""
    out = {"event": ev["event"], "step": ev["step"], "at": round(max(ev["ts"] - start, 0), 2)}
    if ev["event"] == "tool":
        return out | {k: ev[k] for k in ("name", "arguments", "ok")} | {"output": clean(ev["output"])}
    if ev["event"] == "verdict":
        return out | {k: ev[k] for k in ("verdict", "reason")}
    # the text a model writes before a tool call, or its whole reply if it called no tool
    return out | {"content": clean(ev["content"].strip()), "called_tool": bool(ev["tool_calls"]),
                  "tokens": ev["prompt_tokens"] + ev["completion_tokens"]}


def build_run(row: dict, events: list[dict], item: dict, db_root: str | Path) -> dict:
    db = db_path(db_root, row["db_id"])
    sql, answered = row["pred_sql"], row["status"] == "answered"
    end = next(e for e in events if e["event"] == "result")
    if (end["status"], end["sql"]) != (row["status"], sql):
        raise ValueError(f"q{row['question_id']}: the trace and the results file are from different runs")
    ok, note = is_correct(db, sql, item["SQL"])
    if ok != row["sql_correct"]:
        raise ValueError(f"q{row['question_id']}: graded {ok} here ({note}) but {row['sql_correct']} in the run")

    start = end["ts"] - row["seconds"]      # the trace has no start event

    def rows_of(query: str) -> list:
        return hide_contacts(list(SQLSandbox(db, timeout_s=30).execute(query, max_rows=SHOWN_ROWS)))

    return {
        "question_id": row["question_id"], "db_id": row["db_id"], "difficulty": row["difficulty"],
        "question": item["question"], "evidence": item["evidence"], "outcome": outcome(row),
        "events": [shown_event(e, start) for e in events if e["event"] != "result"],
        "result": {"sql": sql} | {k: row[k] for k in (
            "status", "steps", "prompt_tokens", "completion_tokens", "seconds", "detail")},
        "table": rows_of(sql) if answered else None,
        "held": rows_of(sql) if sql and not answered else None,      # what it would have answered
        "gold": item["SQL"], "gold_table": rows_of(item["SQL"]),
        "match": ok if sql else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in MODELS:
        ap.add_argument(f"--trace-{key}", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--db-root", required=True)
    args = vars(ap.parse_args())

    items = {i["question_id"]: i for i in load_items(args["data"])}
    models = []
    for key, m in MODELS.items():
        rows = read_trace(ROOT / m["results"])      # any JSONL file
        by_id = {r["question_id"]: r for r in rows}
        events: dict[int, list[dict]] = {}
        for ev in read_trace(args[f"trace_{key}"]):
            events.setdefault(ev["qid"], []).append(ev)
        counts = Counter(map(outcome, graded(rows)))
        models.append(m | {
            "full_run": {o: counts[o] for o in OUTCOMES},
            "test": full_test(m["results"]),
            "not_graded": sorted(r["question_id"] for r in rows if r["gold_failed"]),
            "limits": {k: rows[0]["settings"]["agent"][k]
                       for k in ("max_steps", "max_tokens", "max_seconds")},
            "runs": [build_run(by_id[q], events[q], items[q], args["db_root"]) for q in pick(rows)]})

    OUT.write_text(json.dumps({
        "source": "BIRD Mini-Dev, https://github.com/bird-bench/mini_dev",
        "license": "CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/",
        "changes": "A selection of questions, with recorded agent runs added. E-mail addresses and phone "
                   f"numbers are hidden, and results are cut to {SHOWN_ROWS} rows.",
        "seed": SEED, "models": models}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1000:.0f} KB)")
    for m in models:
        print(m["name"], "full run:", m["full_run"], "saved:", dict(Counter(r["outcome"] for r in m["runs"])))


if __name__ == "__main__":
    main()
