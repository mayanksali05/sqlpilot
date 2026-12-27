"""The demo page, run headless with a scripted model."""
import json
import shutil

import openai
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from demo.render import plain
from harness import models
from harness.models import FakeModel, ModelReply, tool_reply

GOOD = "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"
WRONG = "SELECT COUNT(*) FROM schools"
PASS = ModelReply(content='{"verdict": "pass", "reason": "ok"}')
REVISE = ModelReply(content='{"verdict": "revise", "reason": "check the county"}')


def answer(sql):
    return tool_reply("final_answer", json.dumps({"sql": sql}))


@pytest.fixture
def ask(db_root, tmp_path, monkeypatch):
    """Open the page, press Ask with scripted replies, return the page."""
    shutil.copytree(db_root, tmp_path / "dev_databases")
    (tmp_path / "mini_dev_sqlite.json").write_text(json.dumps([
        {"question_id": 1, "db_id": "school", "question": "How many schools are in Kent?",
         "evidence": "Kent is a county", "SQL": GOOD, "difficulty": "simple"}]), encoding="utf-8")
    monkeypatch.setenv("SQLPILOT_DATA", str(tmp_path))

    def run(replies, question=None, provider=None, model=None):
        monkeypatch.setattr(models, "ChatModel", lambda *a, **k: model or FakeModel(replies))
        page = AppTest.from_file("../demo/app.py", default_timeout=30).run()
        assert not page.exception
        if provider:
            page.sidebar.selectbox[1].set_value(provider).run()
        if question:
            page.text_area[0].set_value(question).run()
        page.button[0].click().run()
        assert not page.exception
        return page
    return run


def said(items):
    return " ".join(i.value for i in items)


def test_right_answer_is_shown_and_checked(ask):
    page = ask([tool_reply("run_sql", json.dumps({"sql": GOOD})), answer(GOOD), PASS])
    assert "verifier passed" in said(page.success)
    assert page.dataframe[0].value.iloc[0, 0] == 2
    assert "matches the benchmark" in said(page.info)
    assert "Ran a test query" in said(page.markdown)


def test_confident_wrong_answer_is_called_out(ask):
    page = ask([answer(WRONG), PASS])
    assert "false success" in said(page.error)
    assert GOOD in said(page.code)          # the reference query is there to compare


def test_not_sure_shows_no_answer(ask):
    page = ask([answer(WRONG), REVISE] * 3)
    assert "Not sure" in said(page.warning)
    assert not page.success and not page.dataframe


def test_own_question_is_not_graded(ask):
    page = ask([answer(WRONG), PASS], question="How many schools are there?")
    assert page.success and not page.info and not page.error


def test_last_answer_stays_when_a_control_changes(ask):
    page = ask([answer(GOOD), PASS])
    page.text_input[0].set_value("another-model").run()
    assert not page.exception
    assert "verifier passed" in said(page.success)


class Unreachable:
    def chat(self, messages, tools=None):
        raise openai.APIConnectionError(request=None)


def test_unreachable_model_says_what_to_do(ask):
    local = said(ask([], provider="ollama", model=Unreachable()).error)
    assert "Could not reach ollama" in local and "choose another model provider" in local
    hosted = said(ask([], provider="nebius", model=Unreachable()).error)
    assert "Could not reach nebius" in hosted and "internet" in hosted


def test_model_error_is_shown_not_raised(ask):
    page = ask([])      # the scripted model has nothing to say, so the first call fails
    assert "stopped with an error" in said(page.error)


def test_plain_keeps_dollars_and_stars_as_text():
    assert plain("$8000 to $9000, COUNT(*)") == r"\$8000 to \$9000, COUNT(\*)"


@pytest.mark.parametrize("keys, provider, model", [
    (["AWS_BEARER_TOKEN_BEDROCK", "NEBIUS_API_KEY"], "bedrock", "qwen.qwen3-next-80b-a3b-instruct"),
    (["NEBIUS_API_KEY"], "nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507"),
    ([], "ollama", "qwen3:4b-instruct"),
])
def test_starts_on_a_provider_you_have_a_key_for(ask, monkeypatch, keys, provider, model):
    monkeypatch.setattr("harness.env.load_env_file", lambda *a: None)   # ignore a real .env
    for name in ("SQLPILOT_PROVIDER", "AWS_BEARER_TOKEN_BEDROCK", "NEBIUS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name in keys:
        monkeypatch.setenv(name, "test-key")
    page = ask([answer(GOOD), PASS])
    assert page.sidebar.selectbox[1].value == provider
    assert page.sidebar.text_input[0].value == model
