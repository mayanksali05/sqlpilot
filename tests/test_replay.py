"""The replay page and its saved runs. Needs no benchmark data, model or key."""
import html as html_text
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from demo import build_replay
from demo.build_replay import (CONTACT, MODELS, OUT, PER_MODEL, ROOT, build_run, full_test, graded,
                               hide_contacts, outcome, pick, shares)
from eval.run_bird import evaluate, load_items
from eval.score import summarize
from harness.loop import AgentConfig
from harness.models import FakeModel, ModelReply, tool_reply
from harness.tracing import read_trace

SAVED = json.loads(OUT.read_text(encoding="utf-8"))
GOOD = "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"


@pytest.fixture(scope="module")
def html():
    """What replay.py hands to the browser."""
    page = AppTest.from_file("../demo/replay.py", default_timeout=30).run()
    assert not page.exception
    return page.get("iframe")[0].proto.srcdoc


# ---- the page -------------------------------------------------------------
def test_page_carries_the_saved_runs(html):
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.DOTALL).group(1)
    assert json.loads(data) == SAVED
    assert "<" not in data and "__DATA__" not in html       # nothing in the data can end the tag early


def test_page_says_what_it_is(html):
    for text in ("This is a recording.", "no model is running on this page", "is strict", "drawn at random",
                 "BIRD Mini-Dev", "https://creativecommons.org/licenses/by-sa/4.0/"):
        assert text in html


def browser():
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    for folder in ("ProgramFiles", "ProgramFiles(x86)"):
        for exe in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
            path = os.path.join(os.environ.get(folder, ""), exe)
            if os.path.isfile(path):
                return path
    return None


def in_browser(html, script, tmp_path):
    """Open the page, run `script` on it, and return what the script left in `seen`."""
    script += """; document.body.textContent = "SEEN" + JSON.stringify(seen) + "SEEN";"""
    file = tmp_path / "page.html"
    file.write_text(html.replace("</body>", f"<script>{script}</script></body>"), encoding="utf-8")
    dom = subprocess.run([browser(), "--headless", "--disable-gpu", f"--user-data-dir={tmp_path / 'profile'}",
                          "--dump-dom", file.as_uri()], capture_output=True, timeout=60).stdout.decode("utf-8")
    return json.loads(html_text.unescape(dom.split("SEEN")[1]))


@pytest.mark.skipif(not browser(), reason="needs Chrome or Edge")
def test_every_saved_run_draws_in_a_browser(html, tmp_path):
    """Open every run, skip to its result, and compare what is on the page with the saved run."""
    seen = in_browser(html, """
      const seen = [];
      for (const m of document.querySelectorAll("#models button")) {
        m.click();
        for (const b of document.querySelectorAll(".run")) {
          b.click(); $("skip").click();
          seen.push([b.run.question_id, document.querySelectorAll("#log .item").length, $("end").innerText]);
        }
      }""", tmp_path)

    order = {o: i for i, o in enumerate(build_replay.OUTCOMES)}
    runs = [r for m in SAVED["models"] for r in sorted(m["runs"], key=lambda r: order[r["outcome"]])]
    title = {"right": "it matches the reference", "wrong": "does not match the reference",
             "not sure": "Not sure, so no answer", "no answer": "No answer"}
    assert [q for q, _, _ in seen] == [r["question_id"] for r in runs]
    for run, (_, steps, end) in zip(runs, seen):
        assert steps == sum(e["event"] != "model" or bool(e["content"]) for e in run["events"])
        assert title[run["outcome"]] in end and "The benchmark's reference" in end


@pytest.mark.skipif(not browser(), reason="needs Chrome or Edge")
def test_opening_page_and_recording_view(html, tmp_path):
    seen = in_browser(html, """
      const shown = id => getComputedStyle($(id)).display !== "none", seen = {};
      seen.home = $("home").innerText; seen.first = [shown("home"), shown("app")];
      document.querySelector(".do .btn").click();
      seen.run = [run.question_id, shown("home"), shown("rail"), playing > 0];
      $("skip").click(); seen.end = $("end").innerText;
      seen.stage = document.querySelector("#stages [aria-current]").textContent;
      $("present").click(); seen.present = [shown("rail"), shown("leave"), shown("mini")];
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
      seen.back = [shown("rail"), shown("leave")];
      $("about-project").click(); seen.again = shown("home")""", tmp_path)
    assert seen["first"] == [True, False] and seen["again"]
    for text in ("398 test questions", "171→113", "208→187", "77 of the 171", "40 of the 208", "130 to 102 wrong"):
        assert text in seen["home"].replace("\n", "")
    assert seen["run"] == [169, False, True, True]
    assert "The answer it held back" in seen["end"] and "25.3" in seen["end"] and seen["stage"] == "Result"
    assert seen["present"] == [False, True, True] and seen["back"] == [True, False]


def test_opening_page_numbers_come_from_the_results():
    for m in SAVED["models"]:
        assert m["test"] == full_test(m["results"])
        for config, counts in m["test"]["configs"].items():
            s = summarize(read_trace(ROOT / m["results"].replace("/A3_", f"/{config}_")))
            assert counts["right"] == round(s["EX"] * s["n"]) and sum(counts.values()) == s["n"] == 398
            assert counts["wrong"] == round(s["false_success"] * s["n"])


def test_featured_runs_are_what_their_cards_say(html):
    """A card may only claim a catch if the answer the verifier rejected first was really wrong."""
    cards = dict(re.findall(r'^  \[(\d+), "([^"]+)", "', html, re.MULTILINE))
    small = next(m for m in SAVED["models"] if "-4B" in m["name"])
    runs = {str(r["question_id"]): r for r in small["runs"]}
    first = {str(f["question_id"]): f for f in read_trace(
        ROOT / small["results"].replace(".jsonl", "_first_answers.jsonl"))}
    facts = {title: (runs[q]["outcome"], first[q]["first_correct"], first[q]["first_verdict"])
             for q, title in cards.items()}
    assert facts == {
        "It stops a wrong answer": ("not sure", False, "revise"),
        "It gets one right": ("right", True, "pass"),
        "It misses a wrong one": ("wrong", False, "revise"),
        "It rejects a right one": ("not sure", True, "revise")}
    assert (runs["169"]["held"][1], round(runs["169"]["gold_table"][1][0][0], 1)) == ([[0.0]], 25.3)
    assert runs["92"]["gold_table"][1] == [[69]] and runs["92"]["held"][1] == [[2009]]


def test_page_never_treats_data_as_html(html):
    assert not re.search(r"\.(inner|outer)HTML|insertAdjacentHTML|document\.write", html)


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


def test_steps_are_in_time_and_token_order():
    for run in (r for m in SAVED["models"] for r in m["runs"]):
        times, res = [e["at"] for e in run["events"]], run["result"]
        assert times == sorted(times) and times[0] >= 0 and times[-1] <= res["seconds"] + 0.02
        assert sum(e.get("tokens", 0) for e in run["events"]) <= res["prompt_tokens"] + res["completion_tokens"]
        assert (run["table"] is not None) == (run["outcome"] in ("right", "wrong"))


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
    assert [e["event"] for e in run["events"]] == ["model", "tool", "model", "verdict"]
    assert [(e["called_tool"], GOOD in e["content"]) for e in run["events"] if e["event"] == "model"] == [
        (True, False), (False, True)]
    assert run["table"] == [["COUNT(*)"], [[2]]] and run["held"] is None
    assert (run["outcome"], run["match"]) == ("right", True)

    with pytest.raises(ValueError, match="graded True here"):
        build_run(row | {"sql_correct": False}, events, items[0], db_root)
    with pytest.raises(ValueError, match="different runs"):
        build_run(row | {"pred_sql": "SELECT 1"}, events, items[0], db_root)
