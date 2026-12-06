import sqlite3

import pytest

from harness.context import compact_history, full_schema, rank_tables, select_schema
from harness.tools import SQLSandbox, SQLTimeout, dispatch, tool_specs


def test_list_and_describe(db_file):
    box = SQLSandbox(db_file)
    assert box.list_tables() == ["schools", "scores", "unrelated"]
    text = box.describe_table("scores")
    assert "AvgScrMath" in text and "FK" in text


def test_sandbox_is_read_only(db_file):
    box = SQLSandbox(db_file)
    with pytest.raises(sqlite3.OperationalError):
        box.execute("DELETE FROM schools")
    out, ok = dispatch(box, "run_sql", '{"sql": "DROP TABLE schools"}')
    assert not ok and out.startswith("ERROR")
    assert len(box.list_tables()) == 3


def test_row_cap(db_file):
    box = SQLSandbox(db_file, max_rows=2)
    out = box.run_sql("SELECT * FROM schools")
    assert "more rows not shown" in out


def test_timeout(db_file):
    box = SQLSandbox(db_file, timeout_s=0.2)
    slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 100000000) "
            "SELECT COUNT(*) FROM c")
    with pytest.raises(SQLTimeout):
        box.execute(slow)


def test_dispatch_validates_arguments(db_file):
    box = SQLSandbox(db_file)
    out, ok = dispatch(box, "describe_table", "{}")
    assert not ok and "Bad arguments" in out
    out, ok = dispatch(box, "describe_table", "not json")
    assert not ok and "not valid JSON" in out
    out, ok = dispatch(box, "nope", "{}")
    assert not ok and "Unknown tool" in out
    out, ok = dispatch(box, "describe_table", '{"table": "missing"}')
    assert not ok and "No such table" in out


def test_tool_specs_shape():
    names = [s["function"]["name"] for s in tool_specs()]
    assert names == ["list_tables", "describe_table", "sample_rows", "run_sql", "final_answer"]
    run_sql = next(s for s in tool_specs() if s["function"]["name"] == "run_sql")
    assert run_sql["function"]["parameters"]["required"] == ["sql"]


def test_context_picks_relevant_tables(db_file):
    box = SQLSandbox(db_file)
    ranked = rank_tables(box, "Which school has the highest math score?", "math score refers to AvgScrMath")
    assert ranked[0][0] in ("scores", "schools") and ranked[-1][0] == "unrelated"
    text = select_schema(box, "highest math score", "AvgScrMath", top_k=1)
    assert '"scores"' in text and '"schools"' in text  # schools pulled in through the foreign key
    assert "Other tables" in text and "unrelated" in text
    assert "CREATE TABLE" in full_schema(box)


def test_compact_history_keeps_pairing():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(6):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}"}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 1000})
    out = compact_history(msgs, keep_last=4, max_old_chars=50)
    assert len(out) == len(msgs)
    assert len(out[3]["content"]) < 100 and out[3]["tool_call_id"] == "c0"
    assert len(out[-1]["content"]) == 1000
    assert len(msgs[3]["content"]) == 1000  # original untouched


def test_compile_error_runs_nothing(db_file):
    box = SQLSandbox(db_file)
    assert box.compile_error("SELECT name FROM schools") is None
    assert "no such table" in box.compile_error("SELECT * FROM nope")
    assert box.compile_error("select the county column from schools") is not None
