"""What does the verifier change on its own, with every limit held equal?

A3 has larger limits than A2 (10 steps / 50K tokens / 180 s against 8 / 40K / 120 s), so
A3 minus A2 mixes the verifier with the extra room. This compares A3 with itself instead.
Until the first verdict the agent has not heard from the verifier, so the first SQL it
submitted is what the same run would have answered with the verifier off.

Grade the first answers once (needs the trace and the databases), then report:

    python -m eval.verifier_effect results/A3_x_test.jsonl --trace traces/A3_x_test.jsonl \
        --data data/minidev/MINIDEV/mini_dev_sqlite.json --db-root data/minidev/MINIDEV/dev_databases

This writes results/A3_x_test_first_answers.jsonl. With that file in place, the first
argument alone is enough to print the report again.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from harness.loop import extract_sql
from harness.tools import SQLSandbox, parse_args

from .run_bird import db_path, is_correct, load_items
from .score import bootstrap_ci, load


def first_submission(events: list[dict], sandbox: SQLSandbox | None = None) -> dict | None:
    """The first SQL one question submitted to the verifier, or None if it never submitted."""
    at = next((i for i, e in enumerate(events) if e["event"] == "verdict"), None)
    if at is None:
        return None
    verdict = events[at]
    for e in reversed(events[:at]):
        if e["event"] == "tool" and e["name"] == "final_answer" and e["ok"] and e["step"] == verdict["step"]:
            sql = parse_args("final_answer", e["arguments"]).sql.strip().rstrip(";").strip()
            break
        if e["event"] == "model":        # no final_answer call: the SQL was typed as text
            sql = extract_sql(e["content"], sandbox)
            break
    return {"first_sql": sql, "first_verdict": verdict["verdict"], "first_step": verdict["step"]}


def outcome(row: dict) -> str:
    """right | wrong | abstained | failed"""
    if row["status"] == "answered":
        return "right" if row["correct"] else "wrong"
    return "abstained" if row["status"] == "abstained" else "failed"


def effect(rows: list[dict], first: list[dict]) -> dict:
    """Outcome shares with the verifier off and on, and the paired change with a 95% CI."""
    by_id = {str(f["question_id"]): f for f in first}
    on = [outcome(r) for r in rows]
    off = []
    for r, final in zip(rows, on):
        f = by_id.get(str(r["question_id"]))
        # never reached the verifier: it had no say, so the outcome is the same either way
        off.append(final if f is None else "right" if f["first_correct"] else "wrong")
    out = {"n": len(rows)}
    for name, kind in (("EX", "right"), ("false_success", "wrong")):
        a, b = (np.array([o == kind for o in side], dtype=float) for side in (off, on))
        out[name] = {"off": a.mean(), "on": b.mean(), "change": (b - a).mean(), "ci": bootstrap_ci(b - a)}
    graded = Counter((bool(f["first_correct"]), f["first_verdict"] != "pass") for f in first)
    out["wrong_flagged"], out["wrong_total"] = graded[False, True], graded[False, True] + graded[False, False]
    out["right_flagged"], out["right_total"] = graded[True, True], graded[True, True] + graded[True, False]
    return out


def grade_first_answers(rows: list[dict], trace: str, data: str, db_root: str, workers: int = 4) -> list[dict]:
    items = {str(i["question_id"]): i for i in load_items(data)}
    events: dict[str, list[dict]] = {}
    for e in load(trace):
        events.setdefault(str(e["qid"]), []).append(e)

    def one(row: dict) -> dict | None:
        item = items[str(row["question_id"])]
        db = db_path(db_root, item["db_id"])
        sub = first_submission(events.get(str(row["question_id"]), []), SQLSandbox(db))
        if sub is None:
            return None
        ok, note = is_correct(db, sub["first_sql"], item["SQL"])
        return {"question_id": row["question_id"], **sub, "first_correct": ok, "score_note": note}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [f for f in pool.map(one, rows) if f]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="A3 results JSONL")
    p.add_argument("--trace", help="The same run's trace JSONL (only to grade the first answers)")
    p.add_argument("--data")
    p.add_argument("--db-root")
    args = p.parse_args()
    rows = load(args.results)
    saved = Path(args.results).with_name(Path(args.results).stem + "_first_answers.jsonl")
    if args.trace:
        first = grade_first_answers(rows, args.trace, args.data, args.db_root)
        with saved.open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r) + "\n" for r in first)
    first = load(saved)
    e = effect(rows, first)
    print(f"{args.results}: {e['n']} questions, {len(first)} submitted at least one answer")
    for name in ("EX", "false_success"):
        s = e[name]
        print(f"  {name:<14} verifier off {100 * s['off']:.1f}%  on {100 * s['on']:.1f}%  "
              f"change {100 * s['change']:+.1f} ({100 * s['ci'][0]:+.1f} to {100 * s['ci'][1]:+.1f})")
    print(f"  first answers flagged: {e['wrong_flagged']} of {e['wrong_total']} wrong, "
          f"{e['right_flagged']} of {e['right_total']} right")
    failed = sum("gold SQL failed" in f["score_note"] for f in first)
    if failed:
        print(f"  WARNING: {failed} first answer(s) could not be graded because the gold SQL failed")


if __name__ == "__main__":
    main()
