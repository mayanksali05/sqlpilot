"""The verifier's own effect: A3's first submitted SQL against its final outcome."""
import json

from eval.run_bird import evaluate, load_items
from eval.score import load
from eval.verifier_effect import effect, grade_first_answers
from harness.loop import AgentConfig
from harness.models import FakeModel, ModelReply, tool_reply

GOOD = "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"
WRONG = "SELECT COUNT(*) FROM schools"
PASS = ModelReply(content='{"verdict": "pass", "reason": "ok"}')
REVISE = ModelReply(content='{"verdict": "revise", "reason": "check the county"}')


def answer(sql):
    return tool_reply("final_answer", json.dumps({"sql": sql}))


def typed(sql):
    return ModelReply(content=f"```sql\n{sql}\n```")


def test_effect_compares_first_answer_with_final_outcome(db_root, tmp_path):
    data = tmp_path / "data.json"
    data.write_text(json.dumps([
        {"question_id": i, "db_id": "school", "question": f"Kent schools? {i}", "evidence": "",
         "SQL": GOOD, "difficulty": "simple"} for i in range(1, 6)]), encoding="utf-8")
    model = FakeModel([
        answer(WRONG), REVISE, answer(GOOD), PASS,              # 1: wrong first, fixed
        typed(GOOD), REVISE, tool_reply("list_tables", "{}"),   # 2: right first (typed as text), then withheld
        tool_reply("list_tables", "{}"),
        answer(WRONG), PASS,                                    # 3: wrong and passed
        answer(GOOD), PASS,                                     # 4: right and passed
        tool_reply("list_tables", "{}"), tool_reply("list_tables", "{}"),   # 5: never answers
        tool_reply("list_tables", "{}"),
    ])
    out, trace = tmp_path / "a3.jsonl", tmp_path / "a3_trace.jsonl"
    evaluate(model, AgentConfig(name="A3", use_verifier=True, max_steps=3), load_items(data), db_root, out, trace)
    rows = load(out)
    assert [r["status"] for r in rows] == ["answered", "abstained", "answered", "answered", "budget"]

    first = grade_first_answers(rows, str(trace), str(data), str(db_root))
    assert [(f["question_id"], f["first_sql"], f["first_verdict"], f["first_correct"]) for f in first] == [
        (1, WRONG, "revise", False), (2, GOOD, "revise", True), (3, WRONG, "pass", False), (4, GOOD, "pass", True)]

    e = effect(rows, first)
    assert (e["EX"]["off"], e["EX"]["on"]) == (0.4, 0.4)                          # one fixed, one lost
    assert (e["false_success"]["off"], e["false_success"]["on"]) == (0.4, 0.2)
    assert (e["wrong_flagged"], e["wrong_total"], e["right_flagged"], e["right_total"]) == (1, 2, 1, 2)
