"""Live page: type a question and watch the agent work on it, in the same page as the replay.

    python demo/live.py

A small web server that only this computer can reach. It serves demo/replay.html with a "Live" tab
added, runs the A3 agent when you press Ask, and sends each step to the page as it happens, one JSON
line per step. It can use your API key, so do not put it on the internet; share demo/replay.py instead.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import select
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo import agent  # noqa: E402
from demo.build_replay import outcome, shown_event  # noqa: E402
from demo.render import LOCAL, SHOWN_ROWS  # noqa: E402
from eval.run_bird import GOLD_FAILED, db_path, is_correct  # noqa: E402
from harness.env import load_env_file  # noqa: E402
from harness.loop import run_question  # noqa: E402
from harness.models import PROVIDERS  # noqa: E402
from harness.tools import SQLSandbox  # noqa: E402

LABEL = {"ollama": "Ollama on this computer", "llamacpp": "llama.cpp on this computer", "groq": "Groq",
         "gemini": "Google Gemini", "openrouter": "OpenRouter", "nebius": "Nebius", "bedrock": "Amazon Bedrock"}
MAX_BODY = 50_000


class Stopped(Exception):
    """The page closed the connection, so the run must not go on (and must not cost more)."""


class Demo:
    """The databases and example questions, and one agent run at a time."""

    def __init__(self, data: Path):
        self.db_root = data / "dev_databases"
        self.examples = agent.example_questions(str(data / "mini_dev_sqlite.json"))
        self.items = {i["question_id"]: i for items in self.examples.values() for i in items}
        self.databases = sorted(p.name for p in self.db_root.iterdir() if db_path(self.db_root, p.name).exists())
        self.busy = threading.Lock()

    def page(self) -> str:
        """replay.html with the saved runs, plus what the Live tab needs. No reference queries, no keys."""
        limits = {p: agent.config_for(p) for p in PROVIDERS}
        live = {
            "databases": [{
                "id": d, "tables": SQLSandbox(db_path(self.db_root, d)).list_tables(),
                "examples": [{k: i[k] for k in ("question_id", "question", "evidence", "difficulty")}
                             for i in self.examples.get(d, [])]} for d in self.databases],
            "providers": [{
                "id": p, "label": LABEL.get(p, p), "model": agent.DEFAULT_MODEL.get(p, ""), "local": p in LOCAL,
                "key": key, "ready": not key or bool(os.environ.get(key)),
                "limits": {k: getattr(limits[p], k) for k in ("max_steps", "max_tokens", "max_seconds")},
            } for p, (_, key) in PROVIDERS.items()],
            "provider": agent.default_provider()}
        data = json.loads((ROOT / "demo/replay_runs.json").read_text(encoding="utf-8")) | {"live": live}
        # "<" is escaped so no text in the data can end the script tag it sits in
        text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        return (ROOT / "demo/replay.html").read_text(encoding="utf-8").replace("__DATA__", text)

    def problem(self, ask: object) -> str | None:
        """Why this request cannot run, or None."""
        if not isinstance(ask, dict) or not all(
                isinstance(ask.get(k), str) for k in ("db_id", "question", "evidence", "provider", "model")):
            return "The request is not complete."
        if ask["db_id"] not in self.databases or ask["provider"] not in PROVIDERS:
            return "Unknown database or model provider."
        if not ask["question"].strip() or not ask["model"].strip():
            return "Write a question and choose a model first."
        return None

    def run(self, ask: dict, send) -> None:
        """Run the agent. `send` gets each step, then {"event": "done", "run": ...}."""
        model = agent.model_for(ask["provider"], ask["model"].strip())
        cfg = agent.config_for(ask["provider"])
        db, question, hint = db_path(self.db_root, ask["db_id"]), ask["question"].strip(), ask["evidence"].strip()
        start = time.time()

        def on_event(ev: dict) -> None:
            # the result comes in "done", after it was checked; send() still notices a closed page here
            send(None if ev["event"] == "result" else shown_event(ev, start, clean=lambda v: v))

        res = run_question(model, SQLSandbox(db, timeout_s=cfg.sql_timeout_s, max_rows=cfg.max_rows),
                           question, hint, cfg, agent.LiveTracer(on_event)).to_dict()
        send({"event": "done", "run": self.checked(ask, db, question, hint, res)})

    def checked(self, ask: dict, db: Path, question: str, hint: str, res: dict) -> dict:
        """The result with its rows and, for an unchanged example, the benchmark's reference."""
        item = self.items.get(ask.get("question_id"), {})
        if (item.get("db_id"), item.get("question", "").strip(), item.get("evidence", "").strip()) != (
                ask["db_id"], question, hint):
            item = {}           # an edited example is a different question
        run = {"result": res, "table": None, "held": None, "gold": item.get("SQL"), "gold_table": None, "match": None,
               "question_id": item.get("question_id"), "difficulty": item.get("difficulty")}
        if res["status"] == "answered":
            run["table"] = rows_of(db, res["sql"])
        elif res["sql"]:
            try:
                run["held"] = rows_of(db, res["sql"])
            except Exception:       # it was held back, so it may not even run
                pass
        if item:
            ok, note = is_correct(db, res["sql"], item["SQL"])
            if not note.startswith(GOLD_FAILED):
                run["match"], run["gold_table"] = ok if res["sql"] else None, rows_of(db, item["SQL"])
        run["outcome"] = "answered" if res["status"] == "answered" and run["match"] is None else outcome(
            {"status": res["status"], "correct": run["match"]})
        return run


def rows_of(db: Path, sql: str) -> list:
    cols, rows = SQLSandbox(db, timeout_s=30).execute(sql, max_rows=SHOWN_ROWS)
    return [cols, [[for_page(v) for v in row] for row in rows]]


def for_page(v):
    """JavaScript cannot read inf or nan from JSON, and rounds whole numbers above 2**53."""
    if v is None or isinstance(v, str) or (isinstance(v, int) and abs(v) <= 2**53):
        return v
    return v if isinstance(v, float) and math.isfinite(v) else str(v)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def reply(self, code: int, text: str, kind: str = "text/plain") -> None:
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def from_this_computer(self) -> bool:
        """False for a website that points its own name at 127.0.0.1 to get at this page."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self) -> None:
        if not self.from_this_computer():
            self.reply(403, "Open this page from this computer.")
        elif self.path.split("?")[0] == "/":
            self.reply(200, self.server.demo.page(), "text/html")
        else:
            self.reply(404, "Not found")

    def do_POST(self) -> None:
        # Another website can make the browser post here, but not as JSON: that needs our permission first
        if not self.from_this_computer() or self.headers.get("Content-Type") != "application/json":
            return self.reply(403, "Ask from the page itself.")
        size = self.headers.get("Content-Length", "")
        if self.path != "/ask" or not size.isdigit() or int(size) > MAX_BODY:
            return self.reply(400, "Not a question.")
        demo = self.server.demo
        try:
            ask = json.loads(self.rfile.read(int(size)))
        except ValueError:
            return self.reply(400, "Not a question.")
        if why := demo.problem(ask):
            return self.reply(400, why)
        if not demo.busy.acquire(blocking=False):
            return self.reply(409, "The last question is still finishing its step. Try again in a moment.")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                demo.run(ask, self.send_line)
            except (Stopped, ConnectionError):
                pass
            except Exception as e:      # e.g. no API key, or a query that is too slow to show
                self.send_line({"event": "failed", "detail": str(e) or type(e).__name__})
        finally:
            demo.busy.release()

    def send_line(self, line: dict | None) -> None:
        """Send one step, or None to only check that the page is still there."""
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
            raise Stopped
        if line is not None:
            self.wfile.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"       # on Windows this would let two servers share one port

    def __init__(self, demo: Demo, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        self.demo = demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8502)
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = ap.parse_args()
    load_env_file(ROOT / ".env")
    if (provider := agent.default_provider()) not in PROVIDERS:
        sys.exit(f"SQLPILOT_PROVIDER is {provider!r}. Use one of: {', '.join(PROVIDERS)}")
    data = agent.data_dir()
    if not (data / "mini_dev_sqlite.json").exists():
        sys.exit(f"No benchmark data in {data}. See data/README.md to download it.")
    try:
        server = Server(Demo(data), args.port)
    except OSError:
        sys.exit(f"Port {args.port} is in use. Close the other page, or add --port {args.port + 1}")
    url = f"http://localhost:{args.port}"
    print(f"SQLPilot is at {url}  (press Ctrl+C here to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
