"""The live page: the real server and the real page, with a scripted model."""
import http.client
import json
import queue
import re
import subprocess
import threading
import time

import pytest

from demo import live
from harness import models
from harness.models import FakeModel, ModelReply, tool_reply
from tests.test_replay import browser

GOOD = "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"
WRONG = "SELECT COUNT(*) FROM schools"
PASS = ModelReply(content='{"verdict": "pass", "reason": "ok"}')
REVISE = ModelReply(content='{"verdict": "revise", "reason": "check the county"}')
ASK = {"db_id": "school", "question": "How many schools are in Kent?", "evidence": "Kent is a county",
       "question_id": 1, "provider": "ollama", "model": "m"}


def answer(sql):
    return tool_reply("final_answer", json.dumps({"sql": sql}))


@pytest.fixture
def site(db_root, tmp_path, monkeypatch):
    """The server on a free port. site.replies is what the model will say."""
    db_root.rename(tmp_path / "dev_databases")
    (tmp_path / "mini_dev_sqlite.json").write_text(json.dumps([
        {"question_id": 1, "db_id": "school", "question": "How many schools are in Kent?",
         "evidence": "Kent is a county", "SQL": GOOD, "difficulty": "simple"}]), encoding="utf-8")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "secret-key")
    monkeypatch.setenv("SQLPILOT_PROVIDER", "ollama")
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    server = live.Server(live.Demo(tmp_path), 0)
    server.replies, server.port = [], server.server_address[1]
    monkeypatch.setattr(models, "ChatModel", lambda *a, **k: FakeModel(server.replies))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def post(site, ask=ASK, **headers):
    conn = http.client.HTTPConnection("127.0.0.1", site.port, timeout=20)
    conn.request("POST", "/ask", json.dumps(ask), {"Content-Type": "application/json"} | headers)
    return conn, conn.getresponse()


def lines(site, replies, ask=ASK):
    site.replies = replies
    conn, res = post(site, ask)
    assert res.status == 200
    out = [json.loads(x) for x in res.read().splitlines()]
    conn.close()
    return out


def test_right_answer_is_streamed_and_checked(site):
    *steps, done = lines(site, [tool_reply("run_sql", json.dumps({"sql": GOOD})), answer(GOOD), PASS])
    assert [s["event"] for s in steps] == ["model", "tool", "model", "tool", "verdict"]
    assert [s["at"] for s in steps] == sorted(s["at"] for s in steps)
    run = done["run"]
    assert (run["outcome"], run["match"], run["gold"]) == ("right", True, GOOD)
    assert run["table"] == run["gold_table"] == [["COUNT(*)"], [[2]]]


def test_other_outcomes(site):
    assert lines(site, [answer(WRONG), PASS])[-1]["run"]["outcome"] == "wrong"
    unsure = lines(site, [answer(WRONG), REVISE] * 3)[-1]["run"]
    assert (unsure["outcome"], unsure["table"], unsure["match"]) == ("not sure", None, False)
    assert unsure["held"] == [["COUNT(*)"], [[3]]]
    broken = lines(site, [])[-1]["run"]         # the scripted model has nothing to say
    assert (broken["outcome"], broken["result"]["status"]) == ("no answer", "error")


@pytest.mark.parametrize("change", [{"question": "How many schools are there?"}, {"evidence": ""}, {"question_id": None}])
def test_own_question_has_no_reference(site, change):
    run = lines(site, [answer(WRONG), PASS], ASK | change)[-1]["run"]
    assert (run["outcome"], run["gold"], run["gold_table"], run["match"]) == ("answered", None, None, None)


def test_missing_key_is_said_in_plain_words(site, monkeypatch):
    def no_key(*a, **k):
        raise RuntimeError("Set the NEBIUS_API_KEY environment variable to use nebius")
    monkeypatch.setattr(models, "ChatModel", no_key)
    conn, res = post(site)
    assert json.loads(res.read()) == {"event": "failed", "detail": "Set the NEBIUS_API_KEY environment variable to use nebius"}


def test_only_the_page_itself_can_ask(site):
    for headers in ({"Host": "evil.example"}, {"Content-Type": "text/plain"}):
        assert post(site, **headers)[1].status == 403
    assert post(site, ASK | {"db_id": "../school"})[1].status == 400
    assert post(site, ASK | {"question": " "})[1].status == 400
    assert post(site, [])[1].status == 400
    assert site.server_address[0] == "127.0.0.1"


class Slow(FakeModel):
    def chat(self, messages, tools=None):
        time.sleep(0.15)
        return super().chat(messages, tools)


def test_one_run_at_a_time_and_closing_the_page_stops_it(site, monkeypatch):
    model = Slow([tool_reply("list_tables", "{}")] * 10)
    monkeypatch.setattr(models, "ChatModel", lambda *a, **k: model)
    conn, res = post(site)
    res.readline()
    assert post(site)[1].status == 409
    res.close()
    conn.close()
    deadline = time.time() + 5
    while site.demo.busy.locked() and time.time() < deadline:
        time.sleep(0.02)
    assert not site.demo.busy.locked() and len(model.calls) < 6


def test_page_has_no_keys_and_no_reference_queries(site):
    page = site.demo.page()
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL).group(1))
    assert "secret-key" not in page and GOOD not in json.dumps(data["live"])
    ready = {p["id"]: p["ready"] for p in data["live"]["providers"]}
    assert ready["ollama"] and ready["bedrock"] and not ready["nebius"]
    limits = {p["id"]: p["limits"]["max_seconds"] for p in data["live"]["providers"]}
    assert (limits["ollama"], limits["bedrock"]) == (900, 180)


def test_values_json_cannot_carry():
    assert [live.for_page(v) for v in (1, 2.5, "a", None, 2**60, float("inf"), b"x")] == [
        1, 2.5, "a", None, str(2**60), "inf", "b'x'"]


def in_browser(site, script, profile, monkeypatch):
    """Open the page with `script` added, and return what the script sends with report()."""
    script = """<script>
      const report = seen => fetch("seen", { method: "POST", body: JSON.stringify(seen) });
      const until = async f => { while (!f()) await wait(20); };
      (async () => { try { SCRIPT } catch (e) { await report({ error: String(e.stack) }); } })();
    </script>""".replace("SCRIPT", script)
    page = site.demo.page().replace("</body>", script + "</body>")
    monkeypatch.setattr(site.demo, "page", lambda: page)
    reports, do_post = queue.Queue(), live.Handler.do_POST

    def do_post_or_report(self):
        if self.path != "/seen":
            return do_post(self)
        reports.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.reply(200, "")
    monkeypatch.setattr(live.Handler, "do_POST", do_post_or_report)
    # the debugging port keeps a headless browser open until it is closed here
    chrome = subprocess.Popen([browser(), "--headless", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
                               f"--user-data-dir={profile}", f"http://127.0.0.1:{site.port}/"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        seen = reports.get(timeout=60)
    finally:
        chrome.kill()
        chrome.wait()
    assert "error" not in seen, seen
    return seen


@pytest.mark.skipif(not browser(), reason="needs Chrome or Edge")
def test_ask_and_watch_in_a_browser(site, tmp_path, monkeypatch):
    """Pick the example, press Ask, wait for the result; then ask something else and stop it."""
    models_said = [Slow([tool_reply("run_sql", json.dumps({"sql": GOOD})), answer(GOOD), PASS]),
                   Slow([tool_reply("list_tables", "{}")] * 10)]
    monkeypatch.setattr(models, "ChatModel", lambda *a, **k: models_said.pop(0))
    script = """
        const seen = {};
        $("ask-live").click();
        draft.provider = "bedrock"; compose(); seen.hosted = log.innerText;
        draft.provider = "ollama"; compose(); seen.lists = document.querySelectorAll("form select").length;
        seen.first = log.innerText; seen.composing = getComputedStyle($("play")).display;
        [...document.querySelectorAll(".run")].at(-1).click();
        document.querySelector(".go").click();
        seen.button = $("play").textContent;
        await until(() => $("end"));
        seen.end = $("end").innerText; seen.items = document.querySelectorAll("#log .item").length;
        await until(() => !playing); seen.after = $("play").textContent;
        document.querySelector(".new").click();
        const box = document.querySelector("textarea"); box.value = "Something else"; box.oninput({ target: box });
        document.querySelector(".go").click();
        await until(() => run.events.length > 1); $("play").click();
        await until(() => $("end")); seen.stopped = $("end").innerText;
        seen.rail = $("runs").innerText;
        $("models").children[1].click(); seen.saved = document.querySelector(".note").innerText;
        await report(seen);"""
    seen = in_browser(site, script, tmp_path / "profile", monkeypatch)
    assert "Ask a question about a database" in seen["first"] and seen["composing"] == "none"
    assert seen["lists"] == 1 and "Free and private" in seen["first"]     # only the database is a list
    assert not any(t in seen["hosted"] for t in ("provider", "are sent to", "cost money"))
    assert (seen["button"], seen["after"]) == ("Stop", "Replay")
    assert "it matches the reference" in seen["end"] and seen["items"] == 3      # query, answer, verdict
    assert "Stopped" in seen["stopped"]
    assert "Your questions" in seen["rail"] and "stopped" in seen["rail"] and "right" in seen["rail"]
    assert "This is a recording." in seen["saved"]


@pytest.mark.skipif(not browser(), reason="needs Chrome or Edge")
def test_light_and_dark_button(site, tmp_path, monkeypatch):
    """The button switches the colours and says what it will do; the choice is still there after a reload."""
    seen = in_browser(site, """
        const now = () => [getComputedStyle(document.body).backgroundColor, $("theme").title];
        const seen = JSON.parse(sessionStorage.getItem("seen") || "[]");
        seen.push(now());
        if (seen.length === 1) {
          $("theme").click(); seen.push(now());
          $("theme").click(); seen.push(now());
          $("theme").click();
          sessionStorage.setItem("seen", JSON.stringify(seen));
          location.reload();
        } else await report(seen);""", tmp_path / "profile", monkeypatch)
    light, dark = ["rgb(247, 249, 251)", "Switch to dark mode"], ["rgb(16, 22, 30)", "Switch to light mode"]
    first, second = (light, dark) if seen[0] == light else (dark, light)     # starts as the computer is set
    assert seen == [first, second, first, second]
