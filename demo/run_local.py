"""Start Ollama and the demo together. Free, and nothing leaves this computer.

    python demo/run_local.py

Needs Ollama (https://ollama.com) and the model: ollama pull qwen3:4b-instruct
If Ollama is not on the PATH, put its location in .env, e.g. OLLAMA_EXE=E:\\Ollama\\app\\ollama.exe
Press Ctrl+C to stop both.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.env import load_env_file  # noqa: E402

URL = "http://127.0.0.1:11434"
MODEL = "qwen3:4b-instruct"
SETTINGS = {
    # Ollama's default on small GPUs is 4K tokens. The agent's longest prompt with this model was
    # 9,694 tokens in the benchmark, and a cut-off prompt gives wrong answers without any warning.
    "OLLAMA_CONTEXT_LENGTH": "12288",
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",     # halves the memory the context needs
    "OLLAMA_KEEP_ALIVE": "30m",
}


def ask_ollama(path: str) -> dict | None:
    """The JSON reply, or None if Ollama is not answering."""
    try:
        with urllib.request.urlopen(URL + path, timeout=3) as r:
            return json.load(r)
    except OSError:
        return None


def start_ollama(exe: str) -> subprocess.Popen:
    server = subprocess.Popen([exe, "serve"], env={**os.environ, **SETTINGS},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if ask_ollama("/api/version"):
            return server
        time.sleep(0.5)
    stop(server)
    sys.exit("Ollama did not start within 30 seconds.")


def stop(server: subprocess.Popen) -> None:
    if os.name == "nt":     # also ends the model process that Ollama starts
        subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], capture_output=True)
    else:
        server.terminate()


def main() -> None:
    load_env_file(ROOT / ".env")
    server = None
    if ask_ollama("/api/version"):
        print("Ollama is already running, so its own settings apply. The agent needs a context length of "
              f"at least {SETTINGS['OLLAMA_CONTEXT_LENGTH']}; if in doubt, close Ollama and run this again.")
    else:
        exe = os.environ.get("OLLAMA_EXE") or shutil.which("ollama")
        if not exe or not Path(exe).is_file():
            sys.exit("Ollama was not found. Install it from https://ollama.com, or set OLLAMA_EXE in .env.")
        print("Starting Ollama...")
        server = start_ollama(exe)
    try:
        if MODEL not in [m["name"] for m in (ask_ollama("/api/tags") or {}).get("models", [])]:
            sys.exit(f"The model is missing. Download it once (2.5 GB) with: ollama pull {MODEL}")
        print("Starting the demo. Press Ctrl+C here to stop.")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "demo" / "app.py")],
                       env={**os.environ, "SQLPILOT_PROVIDER": "ollama"})
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            stop(server)
            print("Stopped Ollama.")


if __name__ == "__main__":
    main()
