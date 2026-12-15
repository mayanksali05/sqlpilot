import os

from harness.env import load_env_file


def test_load_env_file(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nA_KEY="abc"\nEMPTY_KEY=\nSET_KEY=from-file\n', encoding="utf-8")
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.delenv("EMPTY_KEY", raising=False)
    monkeypatch.setenv("SET_KEY", "from-shell")
    load_env_file(f)
    assert os.environ["A_KEY"] == "abc"
    assert "EMPTY_KEY" not in os.environ
    assert os.environ["SET_KEY"] == "from-shell"
    monkeypatch.delenv("A_KEY")


def test_missing_env_file_is_fine(tmp_path):
    load_env_file(tmp_path / "nope.env")
