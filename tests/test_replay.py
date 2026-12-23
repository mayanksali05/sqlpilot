"""The replay page and its saved runs. Needs no benchmark data, model or key."""
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from demo import build_replay
from demo.build_replay import (CONTACT, MODELS, OUT, PER_MODEL, ROOT, build_run, graded, hide_contacts,
                               outcome, pick, shares)
from demo.render import plain
from eval.run_bird import evaluate, load_items
from harness.loop import AgentConfig
from harness.models import FakeModel, ModelReply, tool_reply
from harness.tracing import read_trace

SAVED = json.loads(OUT.read_text(encoding="utf-8"))
GOOD = "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"


def said(items):
    return " ".join(i.value for i in items)


@pytest.fixture
def page(monkeypatch):
    sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: sleep(min(s, 0.001)))     # no pause between steps
    page = AppTest.from_file("../demo/replay.py", default_timeout=30).run()
    assert not page.exception
    return page


# ---- the page -------------------------------------------------------------
def test_page_says_what_it_is(page):
    assert "recorded runs" in said(page.info) and "No model is running" in said(page.info)
    captions = said(page.caption)
    assert "CC BY-SA 4.0" in captions and "BIRD Mini-Dev" in captions
    # in the main column: a phone hides the sidebar
    assert "strict" in said(page.main.info)
    assert f"Recorded with {SAVED['models'][0]['name']}" in said(page.main.caption)
    assert [m["name"] for m in SAVED["models"]] == page.sidebar.radio[0].options
    assert not page.success and not page.error      # nothing is given away before the replay
    for name in page.sidebar.radio[0].options:
        page.sidebar.radio[0].set_value(name).run()
        assert "The full test is 398 questions." in said(page.sidebar.caption)


@pytest.mark.parametrize("m", range(len(SAVED["models"])))
@pytest.mark.parametrize("ended", build_replay.OUTCOMES)
def test_every_saved_run_plays(page, m, ended):
    model = SAVED["models"][m]
    page.sidebar.radio[0].set_value(page.sidebar.radio[0].options[m]).run()
    page.sidebar.selectbox[0].set_value(ended).run()
    runs = [r for r in model["runs"] if r["outcome"] == ended]
    assert len(page.main.selectbox[0].options) == len(runs)
    for i, run in enumerate(runs):
        page.main.selectbox[0].select_index(i).run()
        page.button[0].click().run()
        assert not page.exception
        steps = said(page.markdown)
        assert plain(run["question"].strip()) in steps
        assert steps.count("**Verifier:**") == sum(e["event"] == "verdict" for e in run["events"])
        checked = said(page.info) + said(page.error)
        if ended == "right":
            assert page.success and "this matches the benchmark" in checked
        elif ended == "wrong":
            assert page.success and "false success" in checked and run["gold"] in said(page.code)
        else:
            assert not page.success
            assert "Not sure" in said(page.warning) if ended == "not sure" else page.warning or page.error


def test_page_loads_neither_the_harness_nor_a_model_client():
    code = ("import sys\nfrom streamlit.testing.v1 import AppTest\n"
            "assert not AppTest.from_file(sys.argv[1], default_timeout=30).run().exception\n"
            "print([m for m in sys.modules if m.split('.')[0] in ('openai', 'harness', 'eval')])")
    done = subprocess.run([sys.executable, "-c", code, str(ROOT / "demo" / "replay.py")],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip().endswith("[]"), done.stdout + done.stderr


# ---- the saved file -------------------------------------------------------
def test_saved_questions_are_the_ones_the_rule_picks():
    for m, spec in zip(SAVED["models"], MODELS.values()):
        rows = read_trace(ROOT / spec["results"])
        by_id = {r["question_id"]: r for r in rows}
        assert [r["question_id"] for r in m["runs"]] == pick(rows) and len(m["runs"]) == PER_MODEL
        assert m["full_run"] == {o: Counter(map(outcome, graded(rows)))[o] for o in build_replay.OUTCOMES}
        for run in m["runs"]:
            row = by_id[run["question_id"]]
            assert (run["outcome"], run["result"]["sql"]) == (outcome(row), row["pred_sql"])


def test_saved_file_is_small_and_has_no_contact_details():
    text = OUT.read_text(encoding="utf-8")
    assert len(text.encode()) < 1_000_000
    assert not CONTACT.search(text)


def test_plain_keeps_dollars_and_stars_as_text():
    assert plain("$8000 to $9000, COUNT(*)") == r"\$8000 to \$9000, COUNT(\*)"


# ---- how it is built ------------------------------------------------------
def test_shares_keep_the_mix():
    assert shares({"right": 220, "wrong": 102, "not sure": 44, "no answer": 32}, 15) == {
        "right": 8, "wrong": 4, "not sure": 2, "no answer": 1}


def test_pick_is_repeatable_and_skips_ungraded_rows():
    rows = [{"question_id": i, "status": "answered", "correct": i % 2 == 0, "gold_failed": i >= 20}
            for i in range(40)]
    assert pick(rows, 6) == pick(rows[::-1], 6)
    assert len(pick(rows, 6)) == 6 and max(pick(rows, 20)) < 20


def test_hide_contacts():
    assert hide_contacts(["a.b@c.org | Academy @ Kings | (651) 555-0100", 1, None]) == [
        "[hidden] | Academy @ Kings | [hidden]", 1, None]


def test_build_run_keeps_typed_answers_and_checks_the_grade(db_root, data_file, tmp_path):
    items = load_items(data_file)[:1]
    out, trace = tmp_path / "r.jsonl", tmp_path / "t.jsonl"
    model = FakeModel([tool_reply("list_tables", "{}"), ModelReply(content=f"```sql\n{GOOD}\n```"),
                       ModelReply(content='{"verdict": "pass", "reason": "ok"}')])
    evaluate(model, AgentConfig(name="A3", use_verifier=True), items, db_root, out, trace, model_name="fake")
    row, events = read_trace(out)[0], read_trace(trace)

    run = build_run(row, events, items[0], db_root)
    assert [e["event"] for e in run["events"]] == ["tool", "model", "verdict"]
    assert run["table"] == [["COUNT(*)"], [[2]]]
    assert (run["outcome"], run["match"]) == ("right", True)

    with pytest.raises(ValueError, match="graded True here"):
        build_run(row | {"sql_correct": False}, events, items[0], db_root)
    with pytest.raises(ValueError, match="different runs"):
        build_run(row | {"pred_sql": "SELECT 1"}, events, items[0], db_root)
