import json

from eval.run_bird import evaluate, load_items
from eval.score import format_table, load, summarize
from harness.loop import AgentConfig, extract_sql, run_question
from harness.models import FakeModel, ModelReply, tool_reply
from harness.tools import SQLSandbox
from harness.tracing import Tracer, read_trace
from harness.verifier import parse_judge

GOOD = "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"
WRONG = "SELECT COUNT(*) FROM schools"


def sql_args(sql):
    return json.dumps({"sql": sql})


def test_extract_sql():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Here you go: select a from t") == "select a from t"
    assert extract_sql("I am not sure") is None


def test_a0_one_shot(db_file):
    model = FakeModel([ModelReply(content=f"```sql\n{GOOD}\n```", prompt_tokens=50, completion_tokens=10)])
    res = run_question(model, SQLSandbox(db_file), "How many schools in Kent?", "",
                       AgentConfig(name="A0", use_loop=False))
    assert res.status == "answered" and res.sql == GOOD
    assert res.steps == 1 and res.prompt_tokens == 50


def test_a1_loop_uses_tools_then_answers(db_file, tmp_path):
    model = FakeModel([
        tool_reply("list_tables", "{}", "c1"),
        tool_reply("run_sql", sql_args("SELECT * FROM school"), "c2"),   # typo -> error observation
        tool_reply("run_sql", sql_args(GOOD), "c3"),
        tool_reply("final_answer", sql_args(GOOD + ";"), "c4"),
    ])
    tracer = Tracer(tmp_path / "t.jsonl")
    res = run_question(model, SQLSandbox(db_file), "How many schools in Kent?", "",
                       AgentConfig(name="A1"), tracer, qid=7)
    assert res.status == "answered" and res.sql == GOOD and res.steps == 4
    # the error was fed back to the model as a tool message
    third_call = model.calls[2]
    assert third_call[-1]["role"] == "tool" and third_call[-1]["content"].startswith("ERROR")
    events = [e["event"] for e in read_trace(tmp_path / "t.jsonl")]
    assert events.count("model") == 4 and events.count("tool") == 4 and events[-1] == "result"


def test_plain_text_answer_is_accepted(db_file):
    model = FakeModel([ModelReply(content=f"The answer is:\n```sql\n{GOOD}\n```")])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1"))
    assert res.status == "answered" and res.sql == GOOD


def test_budget_stops_a_looping_agent(db_file):
    model = FakeModel([tool_reply("list_tables", "{}", f"c{i}") for i in range(10)])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1", max_steps=3))
    assert res.status == "budget" and res.steps == 3 and "step limit" in res.detail


def test_a3_verifier_revise_then_pass(db_file):
    model = FakeModel([
        tool_reply("final_answer", sql_args(WRONG), "c1"),
        ModelReply(content='{"verdict": "revise", "reason": "Missing the Kent county filter."}'),
        tool_reply("final_answer", sql_args(GOOD), "c2"),
        ModelReply(content='{"verdict": "pass", "reason": "Looks right."}'),
    ])
    cfg = AgentConfig(name="A3", use_context=True, use_verifier=True)
    res = run_question(model, SQLSandbox(db_file), "How many schools in Kent county?", "", cfg)
    assert res.status == "answered" and res.sql == GOOD and res.revisions == 1
    # the reviewer's reason went back into the agent's context
    assert "Kent county filter" in model.calls[2][-1]["content"]
    assert res.steps == 2  # judge calls cost tokens but are not agent steps


def test_a3_broken_sql_is_revised_without_calling_the_judge(db_file):
    model = FakeModel([
        tool_reply("final_answer", sql_args("SELECT nope FROM schools"), "c1"),
        tool_reply("final_answer", sql_args(GOOD), "c2"),
        ModelReply(content='{"verdict": "pass", "reason": "ok"}'),
    ])
    cfg = AgentConfig(name="A3", use_verifier=True)
    res = run_question(model, SQLSandbox(db_file), "q", "", cfg)
    assert res.status == "answered" and res.revisions == 1 and len(model.calls) == 3


def test_a3_abstains_when_revisions_run_out(db_file):
    revise = ModelReply(content='{"verdict": "revise", "reason": "Still wrong."}')
    model = FakeModel([
        tool_reply("final_answer", sql_args(WRONG), "c1"), revise,
        tool_reply("final_answer", sql_args(WRONG), "c2"), revise,
    ])
    cfg = AgentConfig(name="A3", use_verifier=True, max_revisions=1)
    res = run_question(model, SQLSandbox(db_file), "q", "", cfg)
    assert res.status == "abstained" and res.revisions == 1


def test_a3_budget_after_revise_is_abstained(db_file):
    # the verifier asks for a fix, then the agent runs out of steps while fixing it
    model = FakeModel([
        tool_reply("final_answer", sql_args(WRONG), "c1"),
        ModelReply(content='{"verdict": "revise", "reason": "Missing the Kent filter."}'),
        tool_reply("run_sql", sql_args(WRONG), "c2"),
        tool_reply("list_tables", "{}", "c3"),
    ])
    cfg = AgentConfig(name="A3", use_verifier=True, max_steps=3)
    res = run_question(model, SQLSandbox(db_file), "q", "", cfg)
    assert res.status == "abstained" and res.revisions == 1 and res.steps == 3
    assert "verifier asked for a fix" in res.detail and "step limit" in res.detail
    assert "Missing the Kent filter." in res.detail


def test_a3_budget_before_any_verdict_stays_budget(db_file):
    model = FakeModel([tool_reply("list_tables", "{}", f"c{i}") for i in range(10)])
    cfg = AgentConfig(name="A3", use_verifier=True, max_steps=3)
    res = run_question(model, SQLSandbox(db_file), "q", "", cfg)
    assert res.status == "budget" and res.revisions == 0 and res.detail == "step limit (3)"


def test_a1_budget_is_unchanged_by_the_a3_rule(db_file):
    # A1 has no verifier, so running out of steps is still "budget"
    model = FakeModel([tool_reply("run_sql", sql_args(WRONG), f"c{i}") for i in range(10)])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1", max_steps=3))
    assert res.status == "budget" and res.sql == WRONG and res.detail == "step limit (3)"


def test_parse_judge():
    assert parse_judge('Sure! {"verdict": "REVISE", "reason": "x"}') == ("revise", "x")
    assert parse_judge("no json here")[0] == "pass"


def test_model_crash_becomes_error_result(db_file):
    res = run_question(FakeModel([]), SQLSandbox(db_file), "q", "", AgentConfig(name="A1"))
    assert res.status == "error" and "ran out" in res.detail


def test_evaluate_scores_and_resumes(db_root, data_file, tmp_path):
    items = load_items(data_file)
    out = tmp_path / "results" / "run.jsonl"
    # q1 answered correctly; q2 answered wrongly (a false success)
    model = FakeModel([
        ModelReply(content=f"```sql\n{GOOD}\n```", prompt_tokens=40, completion_tokens=8),
        ModelReply(content="```sql\nSELECT name FROM schools LIMIT 1\n```", prompt_tokens=40, completion_tokens=8),
    ])
    cfg = AgentConfig(name="A0", use_loop=False)
    assert evaluate(model, cfg, items, db_root, out, tmp_path / "trace.jsonl", workers=1, model_name="fake") == 2
    rows = {r["question_id"]: r for r in load(out)}
    assert rows[1]["correct"] is True and rows[2]["correct"] is False
    # second call finds both ids done and runs nothing (FakeModel has no replies left)
    assert evaluate(model, cfg, items, db_root, out, None, workers=1) == 0

    summary = summarize(load(out))
    assert summary["n"] == 2 and summary["EX"] == 0.5 and summary["false_success"] == 0.5
    assert summary["EX_simple"] == 1.0 and summary["EX_moderate"] == 0.0
    assert "| A0 | fake | 2 | 50.0%" in format_table([summary])


def test_ex_only_credits_answered_results(db_root, data_file, tmp_path):
    q1 = load_items(data_file)[:1]  # gold is GOOD

    # A3: the agent submits the right SQL, but the judge abstains
    out3 = tmp_path / "a3.jsonl"
    judge_abstains = ModelReply(content='{"verdict": "abstain", "reason": "not sure"}')
    model = FakeModel([tool_reply("final_answer", sql_args(GOOD)), judge_abstains])
    evaluate(model, AgentConfig(name="A3", use_verifier=True), q1, db_root, out3)
    row = load(out3)[0]
    assert row["status"] == "abstained" and row["sql_correct"] is True and row["correct"] is False
    s = summarize([row])
    assert s["EX"] == 0.0 and s["over_abstain"] == 1.0 and s["false_success"] == 0.0

    # A1: the agent runs the right SQL, then the step budget ends the run
    out1 = tmp_path / "a1.jsonl"
    model = FakeModel([tool_reply("run_sql", sql_args(GOOD))])
    evaluate(model, AgentConfig(name="A1", max_steps=1), q1, db_root, out1)
    row = load(out1)[0]
    assert row["status"] == "budget" and row["sql_correct"] is True and row["correct"] is False
    assert summarize([row])["EX"] == 0.0


def test_score_ignores_correct_flag_on_unanswered_rows_from_old_files():
    base = {"config": "A3", "model": "m", "difficulty": "simple",
            "prompt_tokens": 0, "completion_tokens": 0, "steps": 1, "seconds": 0.0}
    rows = [{**base, "status": "answered", "correct": True},
            {**base, "status": "abstained", "correct": True}]  # no sql_correct key
    s = summarize(rows)
    assert s["EX"] == 0.5 and s["EX_simple"] == 0.5 and s["over_abstain"] == 0.0


PROSE = "I'll select the county column from schools and count rows."


def test_extract_sql_stops_at_blank_line():
    assert extract_sql("SELECT a FROM t\n\nThis returns every a.") == "SELECT a FROM t"


def test_extract_sql_rejects_prose_that_does_not_compile(db_file):
    box = SQLSandbox(db_file)
    assert extract_sql(PROSE) is not None            # without a sandbox it is only a guess
    assert extract_sql(PROSE, box) is None           # with one, prose is rejected
    assert extract_sql(f"First I select the table. {GOOD}", box) == GOOD
    assert extract_sql(f"```sql\n{WRONG}\n```", box) == WRONG   # fenced: taken as given


def test_a0_prose_reply_is_an_error_not_an_answer(db_file):
    model = FakeModel([ModelReply(content=PROSE)])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A0", use_loop=False))
    assert res.status == "error" and res.sql is None


def test_loop_nudges_on_prose_instead_of_answering(db_file):
    model = FakeModel([ModelReply(content=PROSE), tool_reply("final_answer", sql_args(GOOD))])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1"))
    assert res.status == "answered" and res.sql == GOOD and res.steps == 2
    assert model.calls[1][-1]["role"] == "user" and "final_answer" in model.calls[1][-1]["content"]


def test_settings_are_stored_and_a_mismatch_blocks_resume(db_root, data_file, tmp_path):
    import pytest
    q1 = load_items(data_file)[:1]
    out = tmp_path / "run.jsonl"
    cfg = AgentConfig(name="A0", use_loop=False)
    model = FakeModel([ModelReply(content=f"```sql\n{GOOD}\n```")])
    evaluate(model, cfg, q1, db_root, out, settings={"max_tokens": 1024})
    assert load(out)[0]["settings"] == {"max_tokens": 1024}
    # same settings: resumes and skips the finished question
    assert evaluate(FakeModel([]), cfg, q1, db_root, out, settings={"max_tokens": 1024}) == 0
    # different settings: refuses to mix them into one file
    with pytest.raises(ValueError, match="different settings"):
        evaluate(FakeModel([]), cfg, q1, db_root, out, settings={"max_tokens": 4096})


def test_extract_sql_reads_final_answer_typed_as_text(db_file):
    box = SQLSandbox(db_file)
    # seen from qwen3:4b-instruct: prose, then the tool call written out as text
    reply = f'The query worked. The count is 1.\n\nfinal_answer("{GOOD}")'
    assert extract_sql(reply, box) == GOOD
    assert extract_sql(f"final_answer(sql='{WRONG};')", box) == WRONG
    # a typed final_answer whose SQL does not compile is not taken
    assert extract_sql('final_answer("SELECT nope FROM nowhere")', box) is None


def test_loop_accepts_final_answer_typed_as_text(db_file):
    model = FakeModel([tool_reply("run_sql", sql_args(GOOD), "c1"),
                       ModelReply(content=f'The result is 1.\n\nfinal_answer("{GOOD}")')])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1"))
    assert res.status == "answered" and res.sql == GOOD and res.steps == 2


def test_gold_sql_failure_is_flagged_and_counted(db_root, tmp_path):
    items = [{"question_id": 1, "db_id": "school", "difficulty": "simple", "question": "q",
              "evidence": "", "SQL": "SELECT no_such_column FROM schools"},
             {"question_id": 2, "db_id": "school", "difficulty": "simple", "question": "q",
              "evidence": "", "SQL": GOOD}]
    out = tmp_path / "run.jsonl"
    model = FakeModel([ModelReply(content=f"```sql\n{GOOD}\n```")] * 2)
    evaluate(model, AgentConfig(name="A0", use_loop=False), items, db_root, out)
    rows = {r["question_id"]: r for r in load(out)}
    assert rows[1]["gold_failed"] is True and rows[1]["score_note"].startswith("gold SQL failed")
    assert rows[2]["gold_failed"] is False and rows[2]["correct"] is True
    s = summarize(list(rows.values()))
    assert s["gold_failed"] == 0.5 and s["n_gold_failed"] == 1
    assert "Gold SQL failed" in format_table([s])
    # older files without the key are still caught through the note
    old = {k: v for k, v in rows[1].items() if k != "gold_failed"}
    assert summarize([old])["n_gold_failed"] == 1


def test_gold_failure_is_reported_even_without_a_prediction(db_file):
    from eval.run_bird import is_correct
    ok, note = is_correct(db_file, None, "SELECT no_such_column FROM schools")
    assert not ok and note.startswith("gold SQL failed")


def test_system_prompt_covers_every_prompt_a_config_uses(db_file):
    from harness.loop import AGENT_SYSTEM, ONE_SHOT_SYSTEM, system_prompt
    from harness.verifier import JUDGE_SYSTEM
    assert system_prompt(AgentConfig(name="A0", use_loop=False)) == ONE_SHOT_SYSTEM
    assert system_prompt(AgentConfig(name="A1")) == AGENT_SYSTEM
    a3 = system_prompt(AgentConfig(name="A3", use_context=True, use_verifier=True))
    assert AGENT_SYSTEM in a3 and JUDGE_SYSTEM in a3
    model = FakeModel([tool_reply("final_answer", sql_args(GOOD))])
    run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1"))
    assert model.calls[0][0] == {"role": "system", "content": AGENT_SYSTEM}


def test_extract_sql_reads_a_json_sql_reply(db_file):
    box = SQLSandbox(db_file)
    # seen from gpt-oss-120b on Nebius: final_answer's arguments written as text
    assert extract_sql(json.dumps({"sql": GOOD + ";"}, indent=2), box) == GOOD
    assert extract_sql(f"```json\n{json.dumps({'sql': GOOD})}\n```", box) == GOOD
    # SQL that does not compile, or JSON without a sql string, is not taken
    assert extract_sql('{"sql": "SELECT nope FROM nowhere"}', box) is None
    assert extract_sql('{"answer": 1}', box) is None


def test_loop_accepts_a_json_sql_reply(db_file):
    model = FakeModel([tool_reply("run_sql", sql_args(GOOD), "c1"),
                       ModelReply(content=json.dumps({"sql": GOOD}, indent=2))])
    res = run_question(model, SQLSandbox(db_file), "q", "", AgentConfig(name="A1"))
    assert res.status == "answered" and res.sql == GOOD and res.steps == 2
