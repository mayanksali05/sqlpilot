"""The agent's tools and the read-only SQL sandbox they run in.

The sandbox opens SQLite in read-only mode, stops queries that run too long,
and caps how many rows go back to the model. Tool arguments are validated with
Pydantic before anything touches the database.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError


class SQLTimeout(Exception):
    pass


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class SQLSandbox:
    """Read-only access to one SQLite database."""

    def __init__(self, db_path: str | Path, timeout_s: float = 10.0, max_rows: int = 30,
                 max_cell_chars: int = 200):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self.max_cell_chars = max_cell_chars

    # -- low level ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        return conn

    def execute(self, sql: str, max_rows: int | None = None) -> tuple[list[str], list[tuple]]:
        """Run one statement. Returns (column names, rows). Raises on error or timeout.

        max_rows=None returns every row (used for scoring, not shown to the model).
        """
        conn = self._connect()
        deadline = time.time() + self.timeout_s

        def _check() -> int:
            return 1 if time.time() > deadline else 0

        conn.set_progress_handler(_check, 10_000)
        try:
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall() if max_rows is None else cur.fetchmany(max_rows + 1)
            return cols, rows
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                raise SQLTimeout(f"Query exceeded {self.timeout_s:.0f}s and was stopped") from e
            raise
        finally:
            conn.close()

    def compile_error(self, sql: str) -> str | None:
        """None if SQLite can compile the statement, else the error. Runs nothing (EXPLAIN)."""
        try:
            self.execute(f"EXPLAIN {sql}", max_rows=1)
            return None
        except Exception as e:
            return f"{type(e).__name__}: {e}"

    # -- tools -------------------------------------------------------------
    def list_tables(self) -> list[str]:
        _, rows = self.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            max_rows=None,
        )
        return [r[0] for r in rows]

    def table_info(self, table: str) -> dict[str, Any]:
        """Columns, primary keys and foreign keys of one table."""
        if table not in self.list_tables():
            raise ValueError(f"No such table: {table}. Tables: {', '.join(self.list_tables())}")
        _, cols = self.execute(f"PRAGMA table_info({quote_ident(table)})", max_rows=None)
        _, fks = self.execute(f"PRAGMA foreign_key_list({quote_ident(table)})", max_rows=None)
        return {
            "table": table,
            "columns": [{"name": c[1], "type": c[2] or "", "pk": bool(c[5])} for c in cols],
            "foreign_keys": [{"column": f[3], "ref_table": f[2], "ref_column": f[4]} for f in fks],
        }

    def describe_table(self, table: str) -> str:
        info = self.table_info(table)
        lines = [f"Table {quote_ident(table)}:"]
        for c in info["columns"]:
            pk = " PRIMARY KEY" if c["pk"] else ""
            lines.append(f"  {quote_ident(c['name'])} {c['type']}{pk}")
        for fk in info["foreign_keys"]:
            lines.append(
                f"  FK {quote_ident(fk['column'])} -> {quote_ident(fk['ref_table'])}.{quote_ident(fk['ref_column'] or '')}"
            )
        return "\n".join(lines)

    def sample_rows(self, table: str, n: int = 3) -> str:
        if table not in self.list_tables():
            raise ValueError(f"No such table: {table}. Tables: {', '.join(self.list_tables())}")
        n = max(1, min(n, 10))
        cols, rows = self.execute(f"SELECT * FROM {quote_ident(table)} LIMIT {n}", max_rows=n)
        return self.format_rows(cols, rows)

    def run_sql(self, sql: str) -> str:
        cols, rows = self.execute(sql, max_rows=self.max_rows)
        return self.format_rows(cols, rows)

    def format_rows(self, cols: list[str], rows: list[tuple]) -> str:
        truncated = len(rows) > self.max_rows
        rows = rows[: self.max_rows]
        if not rows:
            return "(0 rows)"

        def cell(v: Any) -> str:
            s = "NULL" if v is None else str(v)
            return s if len(s) <= self.max_cell_chars else s[: self.max_cell_chars] + "..."

        out = [" | ".join(cols)]
        out += [" | ".join(cell(v) for v in r) for r in rows]
        out.append(f"({len(rows)} rows shown" + (", more rows not shown)" if truncated else ")"))
        return "\n".join(out)


# -- tool schemas (validated before dispatch) --------------------------------
class ListTablesArgs(BaseModel):
    pass


class DescribeTableArgs(BaseModel):
    table: str = Field(description="Exact table name")


class SampleRowsArgs(BaseModel):
    table: str = Field(description="Exact table name")
    n: int = Field(default=3, description="How many rows, 1-10")


class RunSQLArgs(BaseModel):
    sql: str = Field(description="One read-only SQLite query")


class FinalAnswerArgs(BaseModel):
    sql: str = Field(description="The final SQLite query that answers the question")


_TOOLS: dict[str, tuple[type[BaseModel], str]] = {
    "list_tables": (ListTablesArgs, "List all table names in the database."),
    "describe_table": (DescribeTableArgs, "Show a table's columns, types and keys."),
    "sample_rows": (SampleRowsArgs, "Show a few example rows from a table."),
    "run_sql": (RunSQLArgs, "Run a read-only SQL query and see the first rows or the error."),
    "final_answer": (FinalAnswerArgs, "Submit the final SQL query. Call this once you are confident."),
}


def tool_specs() -> list[dict]:
    """Tool definitions in the OpenAI function-calling format."""
    specs = []
    for name, (model, desc) in _TOOLS.items():
        schema = model.model_json_schema()
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": schema.get("properties", {}),
                        "required": schema.get("required", []),
                    },
                },
            }
        )
    return specs


def parse_args(name: str, arguments: str) -> BaseModel:
    """Validate a tool call. Raises ValueError with a message the model can act on."""
    if name not in _TOOLS:
        raise ValueError(f"Unknown tool {name!r}. Available: {', '.join(_TOOLS)}")
    try:
        data = json.loads(arguments or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Arguments are not valid JSON: {e}") from e
    try:
        return _TOOLS[name][0].model_validate(data)
    except ValidationError as e:
        raise ValueError(f"Bad arguments for {name}: {e.errors(include_url=False)}") from e


def dispatch(sandbox: SQLSandbox, name: str, arguments: str) -> tuple[str, bool]:
    """Run one tool call. Returns (text for the model, ok flag). Never raises."""
    try:
        args = parse_args(name, arguments)
        if name == "list_tables":
            return ", ".join(sandbox.list_tables()), True
        if name == "describe_table":
            return sandbox.describe_table(args.table), True
        if name == "sample_rows":
            return sandbox.sample_rows(args.table, args.n), True
        if name == "run_sql":
            return sandbox.run_sql(args.sql), True
        if name == "final_answer":
            return "Final answer received.", True
        return f"Unknown tool {name}", False
    except Exception as e:  # errors go back to the model as an observation
        return f"ERROR: {type(e).__name__}: {e}", False
