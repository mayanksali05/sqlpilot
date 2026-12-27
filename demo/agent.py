"""What the two live pages (live.py and app.py) share: which model to use, and how the agent runs."""
from __future__ import annotations

import os
import time
from pathlib import Path

import yaml

from demo.render import LOCAL
from eval.run_bird import load_items, split_items
from harness import models
from harness.loop import AgentConfig
from harness.tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = {"nebius": "Qwen/Qwen3-30B-A3B-Instruct-2507", "ollama": "qwen3:4b-instruct",
                 "bedrock": "qwen.qwen3-next-80b-a3b-instruct",
                 "groq": "openai/gpt-oss-120b", "llamacpp": "local"}
LOCAL_SECONDS = 900                 # per question; the benchmark's A3 limit is 180


class LiveTracer(Tracer):
    """Hands every event to the page as it happens, instead of writing a file."""

    def __init__(self, on_event):
        super().__init__(None)
        self.on_event = on_event

    def log(self, event: str, **fields) -> None:
        self.on_event({"ts": time.time(), "event": event, **fields})


def data_dir() -> Path:
    return Path(os.environ.get("SQLPILOT_DATA", ROOT / "data" / "minidev" / "MINIDEV"))


def example_questions(data_file: str) -> dict[str, list[dict]]:
    """The benchmark's dev questions by database, simple ones first (the test split stays out)."""
    order = ["simple", "moderate", "challenging"]
    by_db: dict[str, list[dict]] = {}
    for item in sorted(split_items(load_items(data_file), "dev"), key=lambda i: order.index(i["difficulty"])):
        by_db.setdefault(item["db_id"], []).append(item)
    return by_db


def default_provider() -> str:
    with_key = [p for p in ("bedrock", "nebius") if os.environ.get(models.PROVIDERS[p][1])]
    return os.environ.get("SQLPILOT_PROVIDER") or (with_key or ["ollama"])[0]


def config_for(provider: str) -> AgentConfig:
    """A3 as in the benchmark. A model on this computer gets more time, because a laptop is slower."""
    cfg = AgentConfig.from_dict(yaml.safe_load((ROOT / "eval/configs/A3.yaml").read_text(encoding="utf-8")))
    if provider in LOCAL:
        cfg.max_seconds = LOCAL_SECONDS
    return cfg


def model_for(provider: str, name: str):
    """Raises RuntimeError if the provider needs an API key that is not set."""
    local = provider in LOCAL
    return models.ChatModel(provider, name, max_tokens=2048, max_retries=0 if local else 2,
                            request_timeout_s=LOCAL_SECONDS if local else 120)
