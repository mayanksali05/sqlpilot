"""Run one harness config over BIRD Mini-Dev and record per-question results.

Example (laptop, Ollama):
    python -m eval.run_bird --config eval/configs/A1.yaml --provider ollama --model qwen3:4b \
        --data data/minidev/MINIDEV/mini_dev_sqlite.json --db-root data/minidev/MINIDEV/dev_databases \
        --split dev --limit 20

Runs are resumable: question ids already in the output file are skipped, so a
Kaggle session that dies at hour 12 or a 429 from a free tier loses nothing.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from harness.loop import AgentConfig, run_question
from harness.tools import SQLSandbox
from harness.tracing import Tracer

DEV_SIZE = 100      # questions used for tuning the harness
SPLIT_SEED = 13     # fixed so the dev / test split never changes


def load_items(data_path: str | Path) -> list[dict]:
    """Load the question file, dropping exact duplicate rows.

    The released mini_dev_sqlite.json repeats questions 137 and 138 word for word.
    Kept in, each copy can land on a different side of the dev/test split, and two
    result rows would share one question_id. A repeated id with different content
    is a data error, so that raises instead of guessing which copy is right.
    """
    with Path(data_path).open(encoding="utf-8") as f:
        raw = json.load(f)
    items, seen = [], set()
    for item in raw:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            items.append(item)
    if len(items) < len(raw):
        print(f"Dropped {len(raw) - len(items)} duplicate question rows; "
              f"{len(items)} unique questions remain.", file=sys.stderr)
    for i, item in enumerate(items):
        item.setdefault("question_id", i)
    counts = Counter(str(item["question_id"]) for item in items)
    clashes = sorted(q for q, n in counts.items() if n > 1)
    if clashes:
        raise ValueError(f"question_id used by different questions: {', '.join(clashes)}")
    return items


def split_items(items: list[dict], split: str) -> list[dict]:
    """Deterministic split: 100 questions for dev, the rest held out as test."""
    if split == "all":
        return items
    ordered = sorted(items, key=lambda x: str(x["question_id"]))
    random.Random(SPLIT_SEED).shuffle(ordered)
    return ordered[:DEV_SIZE] if split == "dev" else ordered[DEV_SIZE:]


def db_path(db_root: str | Path, db_id: str) -> Path:
    return Path(db_root) / db_id / f"{db_id}.sqlite"


def is_correct(db: Path, pred_sql: str | None, gold_sql: str, timeout_s: float = 30.0) -> tuple[bool, str]:
    """Execution accuracy, BIRD style: the two result sets must be equal."""
    if not pred_sql:
        return False, "no prediction"
    box = SQLSandbox(db, timeout_s=timeout_s)
    try:
        _, gold = box.execute(gold_sql, max_rows=None)
    except Exception as e:
        return False, f"gold SQL failed: {e}"
    try:
        _, pred = box.execute(pred_sql, max_rows=None)
    except Exception as e:
        return False, f"pred SQL failed: {type(e).__name__}: {e}"
    return set(pred) == set(gold), ""


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    with out_path.open(encoding="utf-8") as f:
        return {str(json.loads(line)["question_id"]) for line in f if line.strip()}


def evaluate(model, cfg: AgentConfig, items: list[dict], db_root: str | Path, out_path: str | Path,
             trace_path: str | Path | None = None, workers: int = 1, model_name: str = "") -> int:
    """Run every item not already in out_path. Returns how many were run."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tracer = Tracer(trace_path)
    finished = done_ids(out_path)
    todo = [it for it in items if str(it["question_id"]) not in finished]
    lock = threading.Lock()

    def one(item: dict) -> dict:
        db = db_path(db_root, item["db_id"])
        row = {
            "question_id": item["question_id"],
            "db_id": item["db_id"],
            "difficulty": item.get("difficulty", "unknown"),
            "config": cfg.name,
            "model": model_name,
        }
        try:
            box = SQLSandbox(db, timeout_s=cfg.sql_timeout_s, max_rows=cfg.max_rows)
            result = run_question(model, box, item["question"], item.get("evidence", ""),
                                  cfg, tracer, qid=item["question_id"])
            # sql_correct: would the SQL we ended with have been right?
            # correct:     did the agent actually give that answer? Only "answered"
            #              counts; an abstained or out-of-budget run gets no EX credit.
            sql_correct, note = is_correct(db, result.sql, item["SQL"])
            row.update(result.to_dict())
            row.update(pred_sql=row.pop("sql"), sql_correct=sql_correct,
                       correct=sql_correct and result.status == "answered", score_note=note)
        except Exception as e:  # never let one question kill the run
            row.update(status="error", pred_sql=None, sql_correct=False, correct=False,
                       steps=0, prompt_tokens=0,
                       completion_tokens=0, seconds=0.0, revisions=0,
                       detail=f"{type(e).__name__}: {e}", score_note="")
        with lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    n_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, it) for it in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            n_ok += bool(row["correct"])
            print(f"[{i}/{len(todo)}] q{row['question_id']} {row['status']:<9} "
                  f"correct={row['correct']} steps={row['steps']} {row['seconds']}s "
                  f"| running EX {n_ok / i:.1%}", flush=True)
    return len(todo)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML file in eval/configs/")
    p.add_argument("--provider", required=True, help="ollama | llamacpp | groq | gemini | openrouter")
    p.add_argument("--model", required=True, help="Model id as the provider names it")
    p.add_argument("--base-url", default=None, help="Override the provider's base URL")
    p.add_argument("--data", required=True, help="Path to mini_dev_sqlite.json")
    p.add_argument("--db-root", required=True, help="Folder holding <db_id>/<db_id>.sqlite")
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--limit", type=int, default=None, help="Only the first N questions of the split")
    p.add_argument("--workers", type=int, default=1, help="Parallel questions (2-4 on a Kaggle T4)")
    p.add_argument("--out", default=None, help="Results JSONL (default: results/<config>_<model>_<split>.jsonl)")
    args = p.parse_args()

    from harness.models import ChatModel

    with open(args.config, encoding="utf-8") as f:
        cfg = AgentConfig.from_dict(yaml.safe_load(f))
    model = ChatModel(args.provider, args.model, base_url=args.base_url)
    items = split_items(load_items(args.data), args.split)
    if args.limit:
        items = items[: args.limit]
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{cfg.name}_{args.model}_{args.split}")
    out = Path(args.out) if args.out else Path("results") / f"{tag}.jsonl"
    trace = Path("traces") / f"{tag}.jsonl"
    print(f"Config {cfg.name} | {args.provider}:{args.model} | {len(items)} questions -> {out}")
    ran = evaluate(model, cfg, items, args.db_root, out, trace, args.workers,
                   model_name=f"{args.provider}:{args.model}")
    print(f"Done. Ran {ran} new questions. Score with: python -m eval.score {out}")


if __name__ == "__main__":
    main()
