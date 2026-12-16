"""Turn results JSONL files into the ablation table.

    python -m eval.score results/A0_*.jsonl results/A1_*.jsonl --csv results/table.csv

Metrics per file:
  EX             execution accuracy: answered AND correct / all questions
                 (an abstained or out-of-budget run never earns EX credit)
  false_success  answered confidently but wrong / all questions  (the headline number)
  abstain        verifier declined to answer / all questions (in A3 this includes
                 running out of budget after the verifier asked for a fix)
  over_abstain   abstained although the SQL it held was correct / all questions
                 (the price of the verifier being too cautious)
  failed         ran out of budget (with no verifier "revise" pending) or crashed / all questions
  gold_failed    the dataset's own (gold) SQL failed to run, so the row could not be
                 graded and counts as wrong / all questions. Should be 0; if not,
                 the numbers are too low (often slow disk: copy the databases locally)
  tokens, steps, seconds   mean cost per question
Each rate comes with a bootstrap 95% confidence interval.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

DIFFICULTIES = ["simple", "moderate", "challenging"]


def load(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% confidence interval for the mean of a 0/1 (or any numeric) array."""
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    answered = np.array([r["status"] == "answered" for r in rows], dtype=float)
    # gate on status here too, so result files written before this rule score the same way
    correct = answered * np.array([bool(r["correct"]) for r in rows], dtype=float)
    false_success = answered * (1 - correct)
    abstained = np.array([r["status"] == "abstained" for r in rows], dtype=float)
    sql_correct = np.array([bool(r.get("sql_correct", False)) for r in rows], dtype=float)
    over_abstain = abstained * sql_correct
    failed = np.array([r["status"] in ("budget", "error") for r in rows], dtype=float)
    # older files have no gold_failed key, only the note
    gold_failed = np.array([bool(r.get("gold_failed")) or
                            str(r.get("score_note", "")).startswith("gold SQL failed")
                            for r in rows], dtype=float)
    out = {
        "config": rows[0].get("config", "?") if rows else "?",
        "model": rows[0].get("model", "?") if rows else "?",
        "n": n,
        "EX": correct.mean() if n else float("nan"),
        "EX_ci": bootstrap_ci(correct),
        "false_success": false_success.mean() if n else float("nan"),
        "false_success_ci": bootstrap_ci(false_success),
        "abstain": abstained.mean() if n else float("nan"),
        "over_abstain": over_abstain.mean() if n else float("nan"),
        "failed": failed.mean() if n else float("nan"),
        "gold_failed": gold_failed.mean() if n else float("nan"),
        "n_gold_failed": int(gold_failed.sum()),
        "tokens": float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in rows])) if n else 0.0,
        "steps": float(np.mean([r["steps"] for r in rows])) if n else 0.0,
        "seconds": float(np.mean([r["seconds"] for r in rows])) if n else 0.0,
    }
    for d in DIFFICULTIES:
        sub = [bool(r["correct"]) and r["status"] == "answered"
               for r in rows if r.get("difficulty") == d]
        out[f"EX_{d}"] = float(np.mean(sub)) if sub else float("nan")
        out[f"n_{d}"] = len(sub)
    return out


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def format_table(summaries: list[dict]) -> str:
    head = ("| Config | Model | n | EX (95% CI) | False success (95% CI) | Abstain | Abstained but right "
            "| Failed | Gold SQL failed | Simple | Moderate | Challenging | Tokens/q | Steps/q | Sec/q |")
    sep = "|" + " --- |" * 15
    lines = [head, sep]
    for s in summaries:
        lines.append(
            f"| {s['config']} | {s['model']} | {s['n']} "
            f"| {pct(s['EX'])} ({pct(s['EX_ci'][0])}–{pct(s['EX_ci'][1])}) "
            f"| {pct(s['false_success'])} ({pct(s['false_success_ci'][0])}–{pct(s['false_success_ci'][1])}) "
            f"| {pct(s['abstain'])} | {pct(s['over_abstain'])} | {pct(s['failed'])} | {pct(s['gold_failed'])} "
            f"| {pct(s['EX_simple'])} | {pct(s['EX_moderate'])} | {pct(s['EX_challenging'])} "
            f"| {s['tokens']:.0f} | {s['steps']:.1f} | {s['seconds']:.1f} |"
        )
    return "\n".join(lines)


def write_csv(summaries: list[dict], path: str | Path) -> None:
    flat = []
    for s in summaries:
        row = {k: v for k, v in s.items() if not k.endswith("_ci")}
        row["EX_ci_low"], row["EX_ci_high"] = s["EX_ci"]
        row["false_success_ci_low"], row["false_success_ci_high"] = s["false_success_ci"]
        flat.append(row)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def main() -> None:
    p = argparse.ArgumentParser(description="Score SQLPilot result files")
    p.add_argument("files", nargs="+", help="results/*.jsonl")
    p.add_argument("--csv", default=None, help="Also write the table to this CSV file")
    args = p.parse_args()
    summaries = [summarize(load(f)) for f in args.files]
    print(format_table(summaries))
    for f, s in zip(args.files, summaries):
        if s["n_gold_failed"]:
            print(f"WARNING: {f}: {s['n_gold_failed']} row(s) could not be graded because the gold "
                  "SQL failed (see score_note). Their EX counts as 0, so this table is too low.",
                  file=sys.stderr)
    if args.csv:
        write_csv(summaries, args.csv)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
