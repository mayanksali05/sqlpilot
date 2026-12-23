"""The local launcher: clear messages when something is missing, and it cleans up after itself."""
import pytest

from demo import run_local


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    """No real Ollama, no real demo: record what would be started and stopped."""
    exe = tmp_path / "ollama.exe"
    exe.write_text("")
    done = {"stopped": 0, "demo": None}
    monkeypatch.setenv("OLLAMA_EXE", str(exe))
    monkeypatch.setattr(run_local, "start_ollama", lambda path: "server")
    monkeypatch.setattr(run_local, "stop", lambda server: done.update(stopped=done["stopped"] + 1))
    monkeypatch.setattr(run_local.subprocess, "run", lambda cmd, env=None, **k: done.update(demo=env))

    def ollama_says(running, names):
        monkeypatch.setattr(run_local, "ask_ollama", lambda path: (
            {"models": [{"name": n} for n in names]} if path == "/api/tags" else ({"version": "x"} if running else None)))
        return done
    return ollama_says


def test_starts_the_demo_on_ollama_and_stops_it_after(launcher):
    done = launcher(running=False, names=[run_local.MODEL])
    run_local.main()
    assert done["demo"]["SQLPILOT_PROVIDER"] == "ollama"
    assert done["stopped"] == 1


def test_leaves_an_ollama_it_did_not_start(launcher):
    done = launcher(running=True, names=[run_local.MODEL])
    run_local.main()
    assert done["demo"] and done["stopped"] == 0


def test_missing_model_says_how_to_get_it(launcher):
    done = launcher(running=False, names=["qwen3:4b"])
    with pytest.raises(SystemExit, match="ollama pull qwen3:4b-instruct"):
        run_local.main()
    assert done["demo"] is None and done["stopped"] == 1


def test_missing_ollama_says_what_to_do(launcher, monkeypatch, tmp_path):
    launcher(running=False, names=[])
    monkeypatch.setenv("OLLAMA_EXE", str(tmp_path / "nowhere.exe"))
    with pytest.raises(SystemExit, match="Ollama was not found"):
        run_local.main()
